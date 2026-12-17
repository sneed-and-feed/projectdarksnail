"""
Comprehensive tests for `darksnail.cold_kv` and `darksnail.window_expand`.

Covers:
1. CLOCK LRU slab hit/miss/eviction & pinned-block protection across 512 blocks (65,536 tokens @ R_B=128).
2. All-slots-pinned safety (bounded CLOCK scan, zero infinite loops).
3. Exact bit-for-bit gather parity (`atol=0`) and decode attention parity (`< 1e-6` fp32, exact bf16)
   for both Host-RAM and RO `mmap` tiers across Gemma 4 geometry (`H_q=32, H_kv=4, head_dim=512`,
   both `k_eq_v=True` and `k_eq_v=False`), including partial tail blocks & `append_tokens`.
4. Strict Read-Only `mmap` zero-write guarantee (file `st_mtime_ns` and `SHA-256` unchanged after
   100 decode steps with slab misses and evictions).
5. `expand_top_k_blocks_contiguous` uniform & rank-tiered `"16:8:4"` + disjoint Morse-MAD shield:
   exact cardinality `== min(k, N)`, zero duplicates, pinned-block preservation, degenerate edge
   cases (`N < k`, flat arrays, monotone ramps, `NaN`/`-inf`), positive affine invariance,
   plateau-crowding needle rescue, and verifiable Cold-KV coalescing improvement.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from darksnail.cold_kv import (
    GLOBAL_LAYER_INDICES,
    ClockLRUSlab,
    ColdKVTelemetry,
    TieredColdKVCache,
    attend_tiered_cold_kv_decode,
    coalesce_block_runs,
)
from darksnail.window_expand import (
    detect_morse_mad_peaks,
    expand_top_k_blocks_contiguous,
    measure_contiguous_burst_stats,
    parse_expand_spec,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _dense_ref_sparse_decode(
    q: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    block_ids: Sequence[int],
    block_size: int,
    scale: float = 1.0,
) -> torch.Tensor:
    """Reference full-HBM sparse attention over exact token slices of `block_ids`."""
    B, H_q, S_q, D = q.shape
    H_kv = k_full.shape[1]
    S = k_full.shape[2]
    G = H_q // H_kv
    uniq = sorted({int(b) for b in block_ids})
    k_parts = []
    v_parts = []
    for b in uniq:
        s0 = b * block_size
        s1 = min(S, (b + 1) * block_size)
        k_parts.append(k_full[:, :, s0:s1, :])
        v_parts.append(v_full[:, :, s0:s1, :])
    k_sel = torch.cat(k_parts, dim=2)
    v_sel = torch.cat(v_parts, dim=2)
    q_g = q.float().reshape(B, H_kv, G * S_q, D)
    scores = torch.matmul(q_g, k_sel.float().transpose(-2, -1)) * float(scale)
    weights = F.softmax(scores, dim=-1)
    out = torch.matmul(weights, v_sel.float()).reshape(B, H_q, S_q, D)
    return out.to(q.dtype)


# ============================================================================
# 1. CLOCK LRU Slab Residency, Eviction, & Pinning (65,536 tokens / 512 blocks)
# ============================================================================


def test_clock_lru_slab_64k_eviction_and_pinning() -> None:
    """Tests CLOCK LRU hits, misses, evictions, and pinned-block protection across 512 blocks (65,536 tokens)."""
    torch.manual_seed(101)
    num_blocks = 512
    block_size = 128
    seq_len = num_blocks * block_size  # 65,536 tokens (4x past MAX_S=16,384)
    H_kv = 4
    D = 64  # Keep test RAM lightweight while verifying full 512-block / 65,536-token scale

    k_full = torch.randn((1, H_kv, seq_len, D), dtype=torch.float32)

    cache = TieredColdKVCache(
        layer_indices=(5,),
        num_kv_heads=H_kv,
        head_dim=D,
        block_size=block_size,
        slab_blocks=32,
        k_eq_v=True,
        dtype=torch.float32,
        device="cpu",
        pinned_blocks=(0,),
        local_pin_blocks=2,  # pins 510, 511
    )
    nb = cache.prefill_layer(5, k_full, warm_slab=True)
    assert nb == 512
    assert cache.seq_len(5) == 65_536
    assert cache.slabs[5].v_slab is None  # k_eq_v=True stores K once

    pinned = cache.get_pinned_blocks(5)
    assert pinned == (0, 510, 511)
    for pb in pinned:
        assert cache.slabs[5].is_resident(pb)

    # Thrash the 32-slot slab across 200 distinct interior blocks
    for step in range(0, 200, 10):
        req = [0, *range(10 + step, 20 + step), 510, 511]
        k_g, v_g, stats = cache.fetch_blocks(5, req, return_stats=True)
        assert v_g is k_g
        assert stats["ssd_bytes_written"] == 0
        # Pinned blocks MUST stay resident across every single eviction wave
        for pb in pinned:
            assert cache.slabs[5].is_resident(pb), f"Pinned block {pb} was evicted at step {step}"

    tel = cache.get_telemetry(5)
    assert tel.evictions > 100
    assert tel.hits > 0
    assert tel.misses > 0
    assert 0.0 < tel.hit_rate < 1.0
    assert tel.coalesce_ratio > 5.0  # 10-block contiguous misses coalesce cleanly
    assert tel.ssd_bytes_written == 0

    # Re-fetching the last working set must be 100% slab hits (0 misses, 0 bytes transferred)
    last_req = [0, *range(200, 210), 510, 511]
    _, _, hit_stats = cache.fetch_blocks(5, last_req, return_stats=True)
    assert hit_stats["hits"] == len(last_req)
    assert hit_stats["misses"] == 0
    assert hit_stats["hit_rate"] == 1.0
    assert hit_stats["bytes_transferred"] == 0


def test_clock_lru_all_slots_pinned_no_infinite_loop() -> None:
    """Verifies bounded CLOCK scan raises cleanly when all slots are pinned instead of hanging."""
    slab = ClockLRUSlab(slab_blocks=4, num_kv_heads=2, block_size=8, head_dim=16, k_eq_v=True)
    for b in range(4):
        slab.pin_block(b)
        slot, evicted = slab.allocate_slot(b)
        assert slot == b
        assert evicted is False

    # Hitting already-pinned blocks succeeds cleanly
    for b in range(4):
        assert slab.lookup(b) == b

    # Attempting to allocate a 5th unpinned block must terminate immediately with RuntimeError
    with pytest.raises(RuntimeError, match="all 4 slots are pinned"):
        slab.allocate_slot(99)


# ============================================================================
# 2. Exact Bit-for-Bit Parity (Gemma 4 Geometry: H_q=32, H_kv=4, head_dim=512)
# ============================================================================


@pytest.mark.parametrize("k_eq_v", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_exact_parity_gemma4_host_ram_and_mmap(
    tmp_path: Path,
    k_eq_v: bool,
    dtype: torch.dtype,
) -> None:
    """
    Verifies bit-for-bit gather parity (`atol=0`) and exact decode attention parity
    (`<1e-6` fp32 / exact bf16) for Gemma 4 geometry (`H_q=32, H_kv=4, D=512, R_B=128`)
    across both Host-RAM and Read-Only mmap modes, and both `k_eq_v=True` and `False`.
    """
    torch.manual_seed(2026)
    H_q, H_kv, D, RB = 32, 4, 512, 128
    # Non-multiple of RB (10 full blocks + 37-token partial tail block = 1,317 tokens)
    seq_len = 10 * RB + 37
    layer_idx = GLOBAL_LAYER_INDICES[0]  # Layer 5

    k_full = torch.randn((1, H_kv, seq_len, D), dtype=dtype)
    v_full = k_full if k_eq_v else torch.randn((1, H_kv, seq_len, D), dtype=dtype)
    q = torch.randn((1, H_q, 1, D), dtype=dtype)

    host_cache = TieredColdKVCache(
        layer_indices=(layer_idx,),
        num_kv_heads=H_kv,
        head_dim=D,
        block_size=RB,
        slab_blocks=6,
        k_eq_v=k_eq_v,
        dtype=dtype,
        device="cpu",
        pinned_blocks=(0,),
        local_pin_blocks=1,
    )
    host_cache.prefill_layer(layer_idx, k_full, None if k_eq_v else v_full, warm_slab=True)

    state_path = host_cache.save_cold_state(tmp_path / f"gemma4_keqv{k_eq_v}_{dtype}.state")

    selected_blocks = [0, 2, 3, 7, 10]  # includes sink 0, contiguous run (2,3), and partial tail 10
    expected_k = torch.cat(
        [k_full[:, :, b * RB : min(seq_len, (b + 1) * RB), :] for b in selected_blocks], dim=2
    )
    expected_v = torch.cat(
        [v_full[:, :, b * RB : min(seq_len, (b + 1) * RB), :] for b in selected_blocks], dim=2
    )
    ref_out = _dense_ref_sparse_decode(q, k_full, v_full, selected_blocks, block_size=RB, scale=1.0)

    # Check Tier-2 Host RAM mode
    k_host, v_host = host_cache.fetch_blocks(layer_idx, selected_blocks)
    assert torch.equal(k_host, expected_k)
    assert torch.equal(v_host, expected_v)
    if k_eq_v:
        assert v_host is k_host

    out_host = attend_tiered_cold_kv_decode(q, host_cache, layer_idx, selected_blocks, scale=1.0)
    max_err_host = float((out_host.float() - ref_out.float()).abs().max().item())
    if dtype == torch.float32:
        assert max_err_host < 1e-6, f"Host-RAM fp32 max_abs_err={max_err_host}"
    else:
        assert torch.equal(out_host, ref_out), f"Host-RAM bf16 mismatch max_abs_err={max_err_host}"

    # Check Tier-3 Read-Only mmap mode
    with TieredColdKVCache.from_mmap_state(
        state_path, slab_blocks=6, device="cpu", pinned_blocks=(0,), local_pin_blocks=1
    ) as mmap_cache:
        assert mmap_cache.is_mmap_backed is True
        k_mm, v_mm = mmap_cache.fetch_blocks(layer_idx, selected_blocks)
        assert torch.equal(k_mm, expected_k)
        assert torch.equal(v_mm, expected_v)

        out_mm, stats_mm = attend_tiered_cold_kv_decode(
            q, mmap_cache, layer_idx, selected_blocks, scale=1.0, return_stats=True
        )
        max_err_mm = float((out_mm.float() - ref_out.float()).abs().max().item())
        if dtype == torch.float32:
            assert max_err_mm < 1e-6, f"RO mmap fp32 max_abs_err={max_err_mm}"
        else:
            assert torch.equal(out_mm, ref_out), f"RO mmap bf16 mismatch max_abs_err={max_err_mm}"
        assert stats_mm["ssd_bytes_written"] == 0


def test_per_head_decode_attention_and_append_tokens_parity() -> None:
    """Verifies per-head (1, H_kv, K) block selection parity and write-through `append_tokens` coherency."""
    torch.manual_seed(77)
    H_q, H_kv, D, RB = 16, 4, 64, 16
    S_pre, S_app = 100, 25
    k_all = torch.randn((1, H_kv, S_pre + S_app, D), dtype=torch.float32)
    v_all = torch.randn((1, H_kv, S_pre + S_app, D), dtype=torch.float32)

    cache = TieredColdKVCache(
        layer_indices=(5,),
        num_kv_heads=H_kv,
        head_dim=D,
        block_size=RB,
        slab_blocks=6,
        k_eq_v=False,
        dtype=torch.float32,
        pinned_blocks=(0,),
        local_pin_blocks=1,
    )
    cache.prefill_layer(5, k_all[:, :, :S_pre, :], v_all[:, :, :S_pre, :])
    # Append 25 tokens one-by-one and in chunks to exercise partial tail + new block rollover
    cache.append_tokens(5, k_all[:, :, S_pre : S_pre + 10, :], v_all[:, :, S_pre : S_pre + 10, :])
    cache.append_tokens(5, k_all[:, :, S_pre + 10 :, :], v_all[:, :, S_pre + 10 :, :])
    assert cache.seq_len(5) == S_pre + S_app
    nb = cache.num_blocks(5)

    # Full block gather must match k_all, v_all bit-for-bit
    k_g, v_g = cache.fetch_blocks(5, list(range(nb)))
    assert torch.equal(k_g, k_all)
    assert torch.equal(v_g, v_all)

    # Per-head (1, H_kv, K) block selection attention parity
    q = torch.randn((1, H_q, 1, D), dtype=torch.float32)
    per_head_ids = torch.tensor([[[0, 1, 7], [0, 2, 5], [0, 3, 6], [0, 4, 7]]], dtype=torch.long)
    out_tiered = attend_tiered_cold_kv_decode(q, cache, 5, per_head_ids, scale=1.0)

    G = H_q // H_kv
    for h_kv in range(H_kv):
        ref_h = _dense_ref_sparse_decode(
            q[:, h_kv * G : (h_kv + 1) * G, :, :],
            k_all[:, h_kv : h_kv + 1, :, :],
            v_all[:, h_kv : h_kv + 1, :, :],
            per_head_ids[0, h_kv].tolist(),
            block_size=RB,
            scale=1.0,
        )
        err = float((out_tiered[:, h_kv * G : (h_kv + 1) * G, :, :] - ref_h).abs().max().item())
        assert err < 1e-6


# ============================================================================
# 3. RO mmap Zero-Write Guarantee (mtime + SHA-256 unchanged after 100 steps)
# ============================================================================


def test_ro_mmap_zero_write_guarantee_100_decode_steps(tmp_path: Path) -> None:
    """Proves RO mmap `.state` file mtime & SHA-256 remain identical after 100 miss-heavy decode steps."""
    torch.manual_seed(42)
    layers = (5, 11)
    H_kv, D, RB, NB = 4, 64, 32, 64
    seq_len = NB * RB

    builder = TieredColdKVCache(
        layer_indices=layers,
        num_kv_heads=H_kv,
        head_dim=D,
        block_size=RB,
        slab_blocks=8,
        k_eq_v=True,
        dtype=torch.float32,
    )
    for lid in layers:
        builder.prefill_layer(lid, torch.randn((1, H_kv, seq_len, D)), warm_slab=False)

    state_file = builder.save_cold_state(tmp_path / "ro_zero_write.state")
    mtime_before = os.stat(state_file).st_mtime_ns
    sha_before = _sha256_file(state_file)
    size_before = os.stat(state_file).st_size

    rng = np.random.default_rng(123)
    with TieredColdKVCache.from_mmap_state(
        state_file, slab_blocks=8, device="cpu", pinned_blocks=(0,), local_pin_blocks=1
    ) as ro_cache:
        # Verify underlying numpy mmap views are explicitly read-only
        for lid in layers:
            assert ro_cache._stores[lid].mmap_k is not None
            assert ro_cache._stores[lid].mmap_k.flags.writeable is False

        # Run 100 decode steps that force continuous slab misses & evictions
        for step in range(100):
            lid = layers[step % len(layers)]
            start_b = int(rng.integers(1, NB - 5))
            req = [0, start_b, start_b + 1, start_b + 2, NB - 1]
            _, _, stats = ro_cache.fetch_blocks(lid, req, return_stats=True)
            assert stats["ssd_bytes_written"] == 0

        # Also test RAM tail overlay append: still 0 bytes written to disk!
        ro_cache.append_tokens(layers[0], torch.randn((1, H_kv, 5, D)))
        assert ro_cache.seq_len(layers[0]) == seq_len + 5

        tel = ro_cache.get_telemetry()
        assert tel.misses > 100
        assert tel.evictions > 50
        assert tel.ssd_bytes_written == 0

    mtime_after = os.stat(state_file).st_mtime_ns
    sha_after = _sha256_file(state_file)
    size_after = os.stat(state_file).st_size

    assert size_after == size_before
    assert mtime_after == mtime_before
    assert sha_after == sha_before


# ============================================================================
# 4. Contiguous-Window Expansion & Disjoint Morse-MAD Shield
# ============================================================================


def test_parse_expand_spec_variants() -> None:
    assert parse_expand_spec(12) == (12,)
    assert parse_expand_spec("12") == (12,)
    assert parse_expand_spec("16:8:4") == (16, 8, 4)
    assert parse_expand_spec([16, 8, 4]) == (16, 8, 4)
    with pytest.raises(ValueError):
        parse_expand_spec(0)
    with pytest.raises(ValueError):
        parse_expand_spec("16::4")
    with pytest.raises(ValueError):
        parse_expand_spec("")


@pytest.mark.parametrize("expand_spec", ["12", 12, "16:8:4", (8, 4, 2), "1"])
@pytest.mark.parametrize("morse_shield", [0, 12, 16])
def test_expand_exact_cardinality_zero_duplicates_batched(
    expand_spec: object,
    morse_shield: int,
) -> None:
    """Verifies exact cardinality `== k`, zero duplicates, valid bounds, and pinned blocks on (B, H, N)."""
    torch.manual_seed(9)
    B, H, N, k = 2, 4, 256, 48
    scores = torch.randn((B, H, N), dtype=torch.float32)
    pinned = (0, N - 1)

    selected, stats = expand_top_k_blocks_contiguous(
        scores,
        k=k,
        expand_spec=expand_spec,  # type: ignore[arg-type]
        morse_shield=morse_shield,
        morse_width=4,
        pinned_blocks=pinned,
        return_stats=True,
    )
    assert selected.shape == (B, H, k)
    assert selected.dtype == torch.long
    assert stats["k_effective"] == k

    for b in range(B):
        for h in range(H):
            row = selected[b, h].tolist()
            assert len(row) == k
            assert len(set(row)) == k, "Duplicate block index emitted"
            assert all(0 <= x < N for x in row)
            for p in pinned:
                assert p in row, f"Pinned block {p} missing"
            assert row == sorted(row)


def test_rank_tiered_16_8_4_wider_top_peak_than_lower_peaks() -> None:
    """Verifies `"16:8:4"` gives a 16-wide window to peak #1 and tighter 4-wide windows to lower peaks."""
    N = 512
    scores = torch.zeros((N,), dtype=torch.float32)
    # Well-separated peaks at descending amplitudes
    peak_locs = [50, 150, 250, 350, 450]
    peak_vals = [100.0, 50.0, 40.0, 20.0, 10.0]
    for loc, val in zip(peak_locs, peak_vals):
        scores[loc] = val

    selected = expand_top_k_blocks_contiguous(
        scores, k=48, expand_spec="16:8:4", morse_shield=0, pinned_blocks=()
    )
    assert selected.shape == (48,)
    assert len(set(selected.tolist())) == 48

    burst = measure_contiguous_burst_stats(selected)
    runs_by_peak = {}
    for start, length in burst["runs"]:
        for loc in peak_locs:
            if start <= loc < start + length:
                runs_by_peak[loc] = length

    # Top peak (loc=50) gets Tier-0 width 16; middle peaks get 8; lower-rank peaks get 4
    assert runs_by_peak[50] == 16
    assert runs_by_peak[150] == 8
    assert runs_by_peak[350] == 4
    assert runs_by_peak[50] > runs_by_peak[150] > runs_by_peak[350]


def test_expand_edge_cases_n_lt_k_flat_monotone_nan_inf() -> None:
    """Tests degenerate inputs: N < k, k == 0, flat array, monotone ramp, NaN, and -inf."""
    # 1. N < k: exact cardinality == N, zero duplicates
    s_small = torch.tensor([1.0, 5.0, 2.0, 4.0, 3.0])
    sel_small = expand_top_k_blocks_contiguous(s_small, k=20, expand_spec="16:8:4", morse_shield=8)
    assert sel_small.tolist() == [0, 1, 2, 3, 4]

    # 2. k == 0
    sel_zero = expand_top_k_blocks_contiguous(s_small, k=0, expand_spec="12", morse_shield=4)
    assert sel_zero.shape == (0,)

    # 3. Flat constant array: Morse detector emits 0 peaks, fallback preserves exact k
    s_flat = torch.full((128,), 3.14, dtype=torch.float32)
    peaks_flat, _, _, _ = detect_morse_mad_peaks(s_flat.numpy(), morse_width=4)
    assert peaks_flat.size == 0
    sel_flat = expand_top_k_blocks_contiguous(s_flat, k=32, expand_spec="12", morse_shield=12)
    assert sel_flat.shape == (32,)
    assert len(set(sel_flat.tolist())) == 32
    assert 0 in sel_flat.tolist()

    # 4. Monotone ramp: Morse detector emits 0 peaks, fallback preserves exact k
    s_ramp = torch.linspace(-5.0, 25.0, steps=128)
    peaks_ramp, _, _, _ = detect_morse_mad_peaks(s_ramp.numpy(), morse_width=4)
    assert peaks_ramp.size == 0
    sel_ramp = expand_top_k_blocks_contiguous(s_ramp, k=32, expand_spec="16:8:4", morse_shield=12)
    assert sel_ramp.shape == (32,)
    assert len(set(sel_ramp.tolist())) == 32

    # 5. NaN / -inf / masked -1e35 entries: no crash, exact k, zero duplicates, valid indices prioritized
    s_bad = torch.full((100,), float("nan"), dtype=torch.float32)
    s_bad[10:30] = -float("inf")
    s_bad[40:50] = -1e35
    s_bad[70] = 9.0
    s_bad[71] = 12.0
    s_bad[72] = 8.0
    sel_bad = expand_top_k_blocks_contiguous(s_bad, k=24, expand_spec="8", morse_shield=8, pinned_blocks=(0,))
    assert sel_bad.shape == (24,)
    assert len(set(sel_bad.tolist())) == 24
    assert all(0 <= x < 100 for x in sel_bad.tolist())
    assert 0 in sel_bad.tolist()
    assert 71 in sel_bad.tolist()


def test_morse_mad_affine_invariance_and_plateau_crowding_needle_rescue() -> None:
    """
    Verifies:
      1. Exact positive affine invariance (`a * s + b, a > 0`) of Morse-MAD peak detection & selection.
      2. Plateau-crowding needle rescue: vanilla top-k and EXPAND without shield miss a buried
         isolated needle below a broad high plateau, whereas `morse_shield > 0` rescues it at
         strictly identical budget `k` (0 OOD softmax dilution).
    """
    N = 1024
    k = 64
    rng = np.random.default_rng(2026)
    base = rng.normal(loc=0.0, scale=0.05, size=N).astype(np.float64)

    # Broad semantic plateau (220 blocks wide, amplitude ~10.0) that swamps k=64 vanilla slots
    base[100:320] = 10.0 + rng.normal(loc=0.0, scale=0.01, size=220)

    # Buried isolated sharp needle at block 700 (amplitude 5.0 < plateau 10.0, but huge bilateral prominence!)
    needle = 700
    base[needle - 1] = 2.0
    base[needle] = 5.0
    base[needle + 1] = 2.0

    scores = torch.from_numpy(base).float()

    # 1. Vanilla top-k (W=1, no shield) is 100% swamped by plateau -> misses needle
    sel_vanilla = expand_top_k_blocks_contiguous(
        scores, k=k, expand_spec=1, morse_shield=0, pinned_blocks=(0,)
    )
    assert needle not in sel_vanilla.tolist()

    # 2. Pure EXPAND=12 without Morse shield also expands plateau -> misses needle
    sel_expand_only = expand_top_k_blocks_contiguous(
        scores, k=k, expand_spec="12", morse_shield=0, pinned_blocks=(0,)
    )
    assert needle not in sel_expand_only.tolist()

    # 3. EXPAND="16:8:4" + Disjoint Morse-MAD Shield rescues the needle at exact same k=64!
    sel_morse, info = expand_top_k_blocks_contiguous(
        scores, k=k, expand_spec="16:8:4", morse_shield=12, morse_width=4, pinned_blocks=(0,), return_stats=True
    )
    assert sel_morse.shape == (k,)
    assert len(set(sel_morse.tolist())) == k
    assert needle in sel_morse.tolist()
    assert 0 in sel_morse.tolist()
    assert info["morse_peaks_admitted_mean"] >= 1.0

    # 4. Positive affine invariance: s' = 7.5 * s - 42.0 produces identical Morse ranking & output!
    scores_affine = scores * 7.5 - 42.0
    sel_affine = expand_top_k_blocks_contiguous(
        scores_affine, k=k, expand_spec="16:8:4", morse_shield=12, morse_width=4, pinned_blocks=(0,)
    )
    assert torch.equal(sel_morse, sel_affine)


# ============================================================================
# 5. End-to-End Integration: Contiguous Expansion -> Cold-KV Coalescing Speedup
# ============================================================================


def test_contiguous_window_expansion_improves_cold_kv_coalescing() -> None:
    """
    Proves that `expand_top_k_blocks_contiguous` measurably reduces `contiguous_runs` and
    increases `coalesce_ratio` on `TieredColdKVCache.fetch_blocks` vs scattered top-k,
    while preserving exact decode attention parity.
    """
    torch.manual_seed(314)
    H_q, H_kv, D, RB, NB = 16, 4, 64, 32, 256
    seq_len = NB * RB
    k_budget = 36

    # Scattered isolated spikes across 256 blocks
    scores = torch.randn((NB,), dtype=torch.float32)
    for pos in [20, 55, 90, 130, 175, 220]:
        scores[pos] += 10.0

    ids_scattered = expand_top_k_blocks_contiguous(
        scores, k=k_budget, expand_spec=1, morse_shield=0, pinned_blocks=(0,)
    )
    ids_expanded = expand_top_k_blocks_contiguous(
        scores, k=k_budget, expand_spec="12", morse_shield=0, pinned_blocks=(0,)
    )
    ids_tiered = expand_top_k_blocks_contiguous(
        scores, k=k_budget, expand_spec="16:8:4", morse_shield=4, morse_width=4, pinned_blocks=(0,)
    )

    burst_scat = measure_contiguous_burst_stats(ids_scattered)
    burst_exp = measure_contiguous_burst_stats(ids_expanded)
    burst_tier = measure_contiguous_burst_stats(ids_tiered)

    assert burst_exp["run_count"] < burst_scat["run_count"]
    assert burst_exp["mean_run_length"] > burst_scat["mean_run_length"] * 3.0
    assert burst_exp["coalescing_efficiency"] > 0.80
    assert burst_tier["coalescing_efficiency"] > burst_scat["coalescing_efficiency"]

    # Feed both selections through fresh TieredColdKVCache instances (cold slab misses)
    k_full = torch.randn((1, H_kv, seq_len, D), dtype=torch.float32)
    q = torch.randn((1, H_q, 1, D), dtype=torch.float32)

    cache_scat = TieredColdKVCache(
        layer_indices=(5,), num_kv_heads=H_kv, head_dim=D, block_size=RB, slab_blocks=64, k_eq_v=True
    )
    cache_exp = TieredColdKVCache(
        layer_indices=(5,), num_kv_heads=H_kv, head_dim=D, block_size=RB, slab_blocks=64, k_eq_v=True
    )
    cache_scat.prefill_layer(5, k_full, warm_slab=False)
    cache_exp.prefill_layer(5, k_full, warm_slab=False)

    _, stats_scat = attend_tiered_cold_kv_decode(q, cache_scat, 5, ids_scattered, scale=1.0, return_stats=True)
    out_exp, stats_exp = attend_tiered_cold_kv_decode(q, cache_exp, 5, ids_expanded, scale=1.0, return_stats=True)

    # Verify Cold-KV telemetry directly confirms dramatic contiguous-run coalescing improvement
    assert stats_exp["contiguous_runs"] < stats_scat["contiguous_runs"]
    assert stats_exp["coalesce_ratio"] > stats_scat["coalesce_ratio"] * 3.0
    assert stats_exp["ssd_bytes_written"] == 0

    # Verify exact attention parity on the expanded selection
    ref_exp = _dense_ref_sparse_decode(q, k_full, k_full, ids_expanded.tolist(), block_size=RB, scale=1.0)
    assert float((out_exp - ref_exp).abs().max().item()) < 1e-6


def test_coalesce_block_runs_basic() -> None:
    assert coalesce_block_runs([]) == []
    assert coalesce_block_runs([5]) == [(5, 1)]
    assert coalesce_block_runs([10, 0, 11, 2, 1, 12, 10]) == [(0, 3), (10, 3)]
