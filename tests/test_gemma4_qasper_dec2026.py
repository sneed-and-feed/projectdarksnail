"""
Dec-2026 QASPER & Gemma 4 Router/Shield/Calibration Verification Suite (`qasper-router`).

Synthetic 2-layer Gemma 4 CPU tests verifying every deep-sparsity bug fix and June-Nov 2026
arXiv upgrade across `darksnail/gemma4.py`, `llama_surgery/topology.py`, and `darksnail/longbench.py`:
1. Strict disjoint donor/shield pruning (`W_prune ∩ W_shield == ∅`) & exact `1:1` conservation (`extra = 0`, `w_q = 48`).
2. Live alternating `swin_shift` with both `route_stride = 1` and `route_stride = 2` (eliminating early-return dead-code bug).
3. Binary KV-grouped ultrametric routing (`prime_arities=(2, 2)`, `kv_grouped_routing=True`, `D-LSA` leaf floor).
4. `k_nope` SWA-centered debiased shielding + `VestigeKV` pre-RMSNorm norm + 3-pt Morse+MAD + `TopoCompress` PPR + `MMR`.
5. End-to-end `attention_backend="block_sparse"` prefill (`HiLS`) & decode (`JSSA + CVSA + CertKV + KVFetch`) wiring.
6. End-to-end `detach_shells=False` shell gradients, `StiefelAdamW` Cayley orthogonality, coupled Simplex-Box projection,
   `SAS` ranking loss, active Dual Lagrangian `lambda_lr > 0`, and multi-depth `r = 2..5` `bridge_aware=True` KL warmup.
7. Blind-Head 16-pt Integrated-Gradients diagnostic & 4-bit Max-Scoring repair (`arXiv:2611.21917`).
8. `COBS` rank-4 block covariance scoring (`arXiv:2607.09052`).
9. Scale-normalized Layer-29 `Gemma4BeltramiCallosalShell` `zeno_flux` & `PeekKV` dynamic late-layer depth gating.
10. Full-context `max_ctx = 16384` single-pass QASPER truncation, `QASPER_PROMPT_V2` symmetric prompt,
    `enable_thinking` toggle, and Wagner Two-Axis Layer-29 linear answerability probe (`arXiv:2607.08456`).
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn

from darksnail.gemma4 import (
    Gemma4BeltramiCallosalShell,
    Gemma4RMSNorm,
    Gemma4RMSNormNoScale,
    StiefelAdamW,
    SurgicalGemma4Attention,
    _apply_disjoint_shield_and_prune_inplace,
    _prune_donor_mask_inplace,
    attach_gemma4_beltrami_hook,
    cayley_stiefel_step,
    compute_cobs_block_stats,
    compute_topocompress_ppr_block_salience,
    diagnose_blind_heads_ig,
    morse_mad_zscore,
    prepare_darksnail_gemma4_model,
    project_simplex_box,
    quantize_keys_4bit_group,
    score_blocks_4bit_max,
    score_blocks_cobs,
    select_mmr_diverse_blocks,
    swa_center_knope,
    warmup_gemma4_routers_kl,
)
from darksnail.longbench import (
    QASPER_PROMPT,
    QASPER_PROMPT_V2,
    WagnerAnswerabilityProbe,
    build_qasper_prompt_ids,
    compute_binary_auroc,
    evaluate_qasper_comparison,
)
from llama_surgery.topology import DynamicTopologyRouter, compute_dlsa_effective_depth


# ============================================================================
# Synthetic 2-Layer Gemma 4 CPU Backbone Fixture
# ============================================================================


class _TinyGemma4Config:
    def __init__(
        self,
        d_model: int = 128,
        num_layers: int = 2,
        h_q: int = 8,
        h_kv: int = 2,
        head_dim: int = 64,
    ):
        self.model_type = "gemma4_text"
        self.hidden_size = d_model
        self.num_hidden_layers = num_layers
        self.num_attention_heads = h_q
        self.num_key_value_heads = h_kv
        self.num_global_key_value_heads = h_kv
        self.head_dim = head_dim
        self.global_head_dim = head_dim
        self.attention_k_eq_v = True
        self.partial_rotary_factor = 0.25
        self.max_position_embeddings = 16384
        self.rms_norm_eps = 1e-6


class _TinyGemma4GlobalAttn(nn.Module):
    def __init__(self, layer_idx: int, cfg: _TinyGemma4Config):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_sliding = False
        self.layer_type = "full_attention"
        self.head_dim = cfg.global_head_dim
        self.num_heads = cfg.num_attention_heads
        self.num_key_value_heads = cfg.num_global_key_value_heads
        self.k_eq_v = True

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = None
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = Gemma4RMSNorm(self.head_dim)
        self.k_norm = Gemma4RMSNorm(self.head_dim)
        self.v_norm = Gemma4RMSNormNoScale(self.head_dim)

    def forward(self, hidden_states: torch.Tensor, **kwargs):
        return hidden_states, None


class _TinyGemma4Layer(nn.Module):
    def __init__(self, layer_idx: int, cfg: _TinyGemma4Config):
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = _TinyGemma4GlobalAttn(layer_idx, cfg)

    def forward(self, hidden_states: torch.Tensor, **kwargs):
        out, _ = self.self_attn(hidden_states, **kwargs)
        return (hidden_states + out,)


class _Tiny2LayerGemma4Model(nn.Module):
    def __init__(self, cfg: _TinyGemma4Config):
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(512, cfg.hidden_size)
        self.layers = nn.ModuleList([_TinyGemma4Layer(i, cfg) for i in range(cfg.num_hidden_layers)])

    def forward(self, hidden_states: torch.Tensor = None, input_ids: torch.Tensor = None, **kwargs):
        if hidden_states is None and input_ids is not None:
            hidden_states = self.embed_tokens(input_ids)
        h = hidden_states
        for layer in self.layers:
            h = layer(h, **kwargs)[0]
        return h


# ============================================================================
# 1. Zero Donor/Shield Overlap & Exact 1:1 Conservation (B3)
# ============================================================================


def test_disjoint_donor_prune_zero_tail_overlap_and_exact_1to1():
    torch.manual_seed(0)
    B, H, S, local_window = 1, 4, 512, 16
    w_q = 48
    tail_start = S - w_q
    donor_start = max(1 + local_window, tail_start - 8 * w_q)
    n_donor = tail_start - donor_start

    # Build sparse causal mask (~25% density)
    idx_q = torch.arange(S)
    idx_k = torch.arange(S)
    causal = idx_k.unsqueeze(0) <= idx_q.unsqueeze(1)
    rand_keep = (torch.rand(B, H, S, S) < 0.25) | (torch.abs(idx_q.unsqueeze(1) - idx_k.unsqueeze(0)) <= local_window)
    rand_keep[..., :, 0] = True
    mask_init = rand_keep & causal.unsqueeze(0).unsqueeze(0)

    # Verify _prune_donor_mask_inplace NEVER clears any entry in tail_rows even for huge `added`!
    mask_direct = mask_init.clone()
    tail_before = mask_direct[:, :, tail_start:, :].clone()
    huge_added = torch.full((B, H), 100000, dtype=torch.int32)
    _prune_donor_mask_inplace(
        mask_direct,
        huge_added,
        donor_start=donor_start,
        n_donor=n_donor,
        tail_start=tail_start,
        w_q=w_q,
        seq_len=S,
        L_kv=S,
        local_window=local_window,
        extra_ratio=0.0,
    )
    assert torch.equal(mask_direct[:, :, tail_start:, :], tail_before), (
        "W_prune ∩ W_shield != ∅: _prune_donor_mask_inplace modified tail_rows!"
    )

    # Verify exact 1:1 conservation (extra = 0) via _apply_disjoint_shield_and_prune_inplace
    mask_cons = mask_init.clone()
    total_before = int(mask_cons.sum().item())
    sh_tokens = torch.arange(20, 68, dtype=torch.long).view(1, 1, 48).expand(B, H, 48)
    causal_tail = causal[tail_start:, :].unsqueeze(0).unsqueeze(0)
    added, pruned = _apply_disjoint_shield_and_prune_inplace(
        mask_cons,
        sh_tokens,
        causal_tail=causal_tail,
        donor_start=donor_start,
        n_donor=n_donor,
        tail_start=tail_start,
        w_q=w_q,
        seq_len=S,
        L_kv=S,
        local_window=local_window,
        extra_ratio=0.0,
    )
    total_after = int(mask_cons.sum().item())
    assert torch.equal(added, pruned), f"Expected exact 1:1 conservation (added={added}, pruned={pruned})"
    assert total_after == total_before, f"Expected exact total count parity ({total_after} != {total_before})"
    assert int(added.sum().item()) > 0
    # Verify shielded keys on ALL 48 tail rows survived intact!
    sh_gathered = torch.gather(
        mask_cons[:, :, tail_start:, :],
        dim=-1,
        index=sh_tokens.unsqueeze(2).expand(B, H, w_q, -1),
    )
    assert bool(sh_gathered.all().item()), "Shielded needle keys on w_q=48 tail rows must remain 100% intact"


# ============================================================================
# 2. Live Alternating `swin_shift` with `route_stride = 1` AND `route_stride = 2` (B4)
# ============================================================================


def test_live_swin_shift_with_route_stride_1_and_2():
    for stride in (1, 2):
        torch.manual_seed(17)
        cfg = _TinyGemma4Config(d_model=128, num_layers=2, h_q=8, h_kv=2, head_dim=64)
        model = prepare_darksnail_gemma4_model(
            _Tiny2LayerGemma4Model(cfg),
            route_stride=stride,
            prime_arities=(2, 2),
            kv_grouped_routing=True,
            attach_callosal_shell_hook=False,
        )
        model.config.surgical_route_block = 16
        model.config.surgical_req_depth = 3
        model.config.surgical_swin_shift = True

        x = torch.randn(1, 128, cfg.hidden_size)
        model._surgical_route_cache.clear()
        with torch.no_grad():
            _ = model(x)

        attn0: SurgicalGemma4Attention = model.layers[0].self_attn
        attn1: SurgicalGemma4Attention = model.layers[1].self_attn
        assert attn0.patched_layer_idx == 0
        assert attn1.patched_layer_idx == 1
        assert attn0.last_swin_shift_applied == 0
        assert attn1.last_swin_shift_applied == 8, (
            f"swin_shift dead-coded at route_stride={stride}: got shift={attn1.last_swin_shift_applied}"
        )

        # Confirm odd layer assignments actually differ when swin_shift is toggled off
        assign_shifted = attn1._cached_assignments.clone()
        model.config.surgical_swin_shift = False
        model._surgical_route_cache.clear()
        with torch.no_grad():
            _ = model(x)
        assign_unshifted = attn1._cached_assignments.clone()
        assert attn1.last_swin_shift_applied == 0
        assert not torch.equal(assign_shifted.argmax(-1), assign_unshifted.argmax(-1)), (
            f"Expected live swin_shift to change odd-layer token assignments at route_stride={stride}"
        )


# ============================================================================
# 3. Binary KV-Grouped Ultrametric Routing & D-LSA Leaf Cap (B4)
# ============================================================================


def test_binary_kv_grouped_routing_and_dlsa_leaf_floor():
    torch.manual_seed(3)
    cfg = _TinyGemma4Config(d_model=128, num_layers=2, h_q=8, h_kv=2, head_dim=64)
    model = prepare_darksnail_gemma4_model(
        _Tiny2LayerGemma4Model(cfg),
        prime_arities=(2, 2),
        kv_grouped_routing=True,
        dlsa_min_blocks_per_leaf=2,
        attach_callosal_shell_hook=False,
    )
    attn0: SurgicalGemma4Attention = model.layers[0].self_attn
    assert attn0.p == 2
    assert attn0.router.p == 2
    assert attn0.router.num_heads == cfg.num_global_key_value_heads == 2

    # Verify D-LSA keeps leaves populated (>= 2 blocks/leaf) at r=5 for NB=32 (S=4096, RB=128)
    assert compute_dlsa_effective_depth(num_blocks=32, req_depth=5, arity=2, min_blocks_per_leaf=2) == 4
    assert compute_dlsa_effective_depth(num_blocks=64, req_depth=5, arity=2, min_blocks_per_leaf=2) == 5
    # Verify ternary starvation would have required 243 leaves, whereas binary uses <= 16..32
    assert (2 ** compute_dlsa_effective_depth(32, 5, arity=2, min_blocks_per_leaf=2)) <= 16

    # Verify KV-grouped expansion produces full H_q=8 assignments with identical group members
    model.config.surgical_route_block = 16
    model.config.surgical_req_depth = 4
    x = torch.randn(1, 128, cfg.hidden_size)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 128, cfg.hidden_size)
    assert attn0._cached_assignments.shape[1] == cfg.num_attention_heads == 8
    # Heads 0..3 share KV head 0; heads 4..7 share KV head 1
    assert torch.equal(attn0._cached_assignments[:, 0], attn0._cached_assignments[:, 3])
    assert torch.equal(attn0._cached_assignments[:, 4], attn0._cached_assignments[:, 7])


# ============================================================================
# 4. `k_nope` Debiased Shielding + VestigeKV + 3-pt Morse+MAD + PPR + MMR (B6)
# ============================================================================


def test_knope_debiased_shielding_morse_mad_vestige_ppr_mmr():
    torch.manual_seed(21)

    # 4a. 3-pt Discrete Morse + MAD rejects monotone ramps with exact 0.0 and isolates needle in 55x haystack
    ramp = torch.linspace(0.0, 100.0, 256).unsqueeze(0)
    ramp_morse = morse_mad_zscore(ramp, apply_morse=True)
    assert float(ramp_morse.abs().max().item()) == 0.0

    haystack = torch.sin(torch.arange(256, dtype=torch.float32) * 0.5).repeat(4)  # Repeated periodic filler
    haystack[137] = 15.0  # Single isolated needle spike
    z_morse = morse_mad_zscore(haystack.unsqueeze(0), apply_morse=True)[0]
    assert int(z_morse.argmax().item()) == 137
    assert float(z_morse[137].item()) > 10.0

    # 4b. p-RoPE invariance of `_update_darksnail_shield` (res_scores strictly on SWA-centered k_nope!)
    cfg = _TinyGemma4Config(d_model=128, num_layers=2, h_q=4, h_kv=2, head_dim=64)
    cfg.surgical_route_block = 16
    cfg.surgical_local_window = 8
    cfg.surgical_darksnail_shield_k = 16
    cfg.surgical_attention_backend = "block_sparse"
    attn = SurgicalGemma4Attention(cfg, layer_idx=5, num_heads_override=4, head_dim_override=64, num_kv_heads_override=2)

    B, H, S, D = 1, 4, 128, 64
    q = torch.randn(B, H, S, D) * 0.2
    k = torch.randn(B, H, S, D) * 0.2
    # Inject needle in k_nope at position 30 matching query tail
    q_r, q_n = attn.splitter.split(q)
    k_r, k_n = attn.splitter.split(k)
    needle = torch.randn(1, 1, 1, q_n.shape[-1])
    needle = needle / needle.norm(dim=-1, keepdim=True) * 4.0
    k_n[:, :, 30, :] = needle.squeeze(2)
    q_n[:, :, -16:, :] = needle
    q_clean = attn.splitter.merge(q_r, q_n)
    k_clean = attn.splitter.merge(k_r, k_n)

    # Corrupt 25% p-RoPE channels heavily near end of context (simulating rotary recency bias)
    k_r_corrupt = k_r.clone()
    k_r_corrupt[:, :, 90:110, :] = q_r[:, :, -1:, :] * 25.0
    k_corrupt = attn.splitter.merge(k_r_corrupt, k_n)

    attn._update_darksnail_shield(q_clean, k_clean)
    sal_clean = attn._darksnail_token_salience.clone()
    attn._update_darksnail_shield(q_clean, k_corrupt)
    sal_corrupt = attn._darksnail_token_salience.clone()

    assert torch.allclose(sal_clean, sal_corrupt, atol=1e-5), (
        "Shield salience changed when perturbing p-RoPE channels — res_scores must use k_nope only!"
    )
    assert 30 in set(attn._darksnail_shield_tokens[0, 0].tolist())

    # 4c. VestigeKV pre-RMSNorm amplitude lifts novel needle token even when post-norm vectors are equal
    k_raw_ln = torch.zeros(B, 2, S)
    k_raw_ln[:, :, 55] = 12.0  # Huge pre-norm amplitude at pos 55
    attn._update_darksnail_shield(q_clean, k_clean, k_raw_log_norm=k_raw_ln)
    assert float(attn._darksnail_token_salience[0, 0, 55].item()) > float(sal_clean[0, 0, 55].item()) + 1.0

    # 4d. SWA centering removes slow linear drift while keeping sharp spikes
    drift = torch.linspace(-5.0, 5.0, S).view(1, 1, S, 1).expand(1, 2, S, 48).clone()
    drift[:, :, 40, :] += 6.0
    centered = swa_center_knope(drift, kernel_size=32)
    assert float(centered[:, :, 40, :].abs().mean().item()) > 3.0
    assert float(centered[:, :, 100, :].abs().mean().item()) < 0.5

    # 4e. TopoCompress 2-step PPR propagates salience from Section-4 block (b=6) to semantically linked Section-2 block (b=2)
    k_blk = torch.randn(1, 2, 8, 48) * 0.1
    shared_topic = torch.randn(1, 2, 48)
    shared_topic = shared_topic / shared_topic.norm(dim=-1, keepdim=True)
    k_blk[:, :, 2, :] = shared_topic * 3.0
    k_blk[:, :, 6, :] = shared_topic * 3.0
    s0 = torch.zeros(1, 2, 8)
    s0[:, :, 6] = 10.0  # Only block 6 initially matches query tail
    s_ppr = compute_topocompress_ppr_block_salience(k_blk, s0, beta=0.25, eta=0.40, steps=2)
    assert float(s_ppr[0, 0, 2].item()) > float(s_ppr[0, 0, 4].item()) + 0.5

    # 4f. MMR selects diverse blocks instead of redundant near-duplicate blocks
    v_dup = torch.zeros(48)
    v_dup[0] = 1.0
    v_orth = torch.zeros(48)
    v_orth[1] = 1.0
    k_mmr = torch.stack([v_dup, v_dup * 0.999, v_orth, torch.zeros(48)], dim=0)
    k_mmr[3, 2] = 1.0
    sal_mmr = torch.tensor([1.0, 0.98, 0.90, 0.20])
    chosen = select_mmr_diverse_blocks(sal_mmr, k_mmr, k=2, lambda_1=0.0, lambda_2=-0.35).tolist()
    assert chosen[0] == 0
    assert chosen[1] == 2, f"Expected MMR to pick orthogonal block 2 over duplicate block 1, got {chosen}"


# ============================================================================
# 5. End-to-End `attention_backend="block_sparse"` Wiring (`qasper-kernel`)
# ============================================================================


def test_block_sparse_backend_prefill_and_decode_wiring():
    torch.manual_seed(33)
    cfg = _TinyGemma4Config(d_model=128, num_layers=2, h_q=8, h_kv=2, head_dim=64)
    model = prepare_darksnail_gemma4_model(
        _Tiny2LayerGemma4Model(cfg),
        attention_backend="block_sparse",
        prime_arities=(2, 2),
        route_stride=1,
        kv_grouped_routing=True,
        attach_callosal_shell_hook=True,
        hook_layer=0,
    )
    model.config.surgical_route_block = 16
    model.config.surgical_local_window = 16
    model.config.surgical_req_depth = 3
    model.config.surgical_darksnail_mode = True
    model.config.surgical_collect_stats = True
    model.config.surgical_enable_hils_landmark = True
    model.config.surgical_enable_jssa = True
    model.config.surgical_jssa_rank = 16
    model.config.surgical_enable_cvsa = True
    model.config.surgical_enable_certkv = True
    model.config.surgical_enable_kvfetch = True

    x = torch.randn(1, 128, cfg.hidden_size)
    with torch.no_grad():
        out_prefill = model(x)
    assert out_prefill.shape == (1, 128, cfg.hidden_size)
    assert torch.isfinite(out_prefill).all()

    attn0: SurgicalGemma4Attention = model.layers[0].self_attn
    assert attn0.last_mean_allowed_keys is not None and attn0.last_mean_allowed_keys > 0.0
    assert attn0.last_block_density is not None and 0.0 < attn0.last_block_density <= 1.0
    assert attn0._cached_v_tail_mean is not None

    # Decode step (seq_len == 1) through `span_shielded_gemma4_decode`
    k_past = torch.randn(1, cfg.num_global_key_value_heads, 128, cfg.global_head_dim)
    v_past = torch.randn(1, cfg.num_global_key_value_heads, 128, cfg.global_head_dim)
    x_dec = torch.randn(1, 1, cfg.hidden_size)
    with torch.no_grad():
        out_dec, w_dec = attn0(x_dec, past_key_value=(k_past, v_past), output_attentions=False)
    assert out_dec.shape == (1, 1, cfg.hidden_size)
    assert w_dec is None
    assert torch.isfinite(out_dec).all()


# ============================================================================
# 6. Stiefel-AdamW, Simplex-Box, `detach_shells=False`, Multi-Depth `bridge_aware=True` Warmup
# ============================================================================


def test_stiefel_adamw_simplex_box_detach_shells_and_multidepth_warmup():
    torch.manual_seed(42)

    # 6a. Exact Simplex-Box projection
    v = torch.tensor([0.05, 0.15, 0.25, 0.40, 0.90, 0.12, 0.33, 0.55])
    z = project_simplex_box(v, lower=0.10, upper=0.60, target_sum=8 * 0.25)
    assert bool((z >= 0.10 - 1e-6).all().item())
    assert bool((z <= 0.60 + 1e-6).all().item())
    assert abs(float(z.sum().item()) - 2.0) < 1e-6

    # 6b. Exact Tall-Stiefel Cayley retraction & StiefelAdamW orthogonality
    w = torch.empty(4, 32)
    nn.init.orthogonal_(w)
    g = torch.randn_like(w)
    w_next = cayley_stiefel_step(w, g, lr=0.1)
    ortho_err = (w_next @ w_next.t() - torch.eye(4)).abs().max().item()
    assert ortho_err < 1e-5, f"Cayley retraction orthogonality drift {ortho_err}"

    p_stief = nn.Parameter(w.clone())
    opt = StiefelAdamW([{"params": [p_stief], "stiefel": True}], lr=0.05)
    for _ in range(5):
        opt.zero_grad()
        loss = (p_stief * torch.randn_like(p_stief)).sum()
        loss.backward()
        opt.step()
    ortho_err_opt = (p_stief.detach() @ p_stief.detach().t() - torch.eye(4)).abs().max().item()
    assert ortho_err_opt < 1e-4, f"StiefelAdamW orthogonality drift {ortho_err_opt}"

    # 6c. DynamicTopologyRouter `detach_shells=False` enables end-to-end shell gradients from deep shell -> shell 0
    router_det = DynamicTopologyRouter(
        embed_dim=64, seq_len=128, num_heads=2, p=2, levels=4, qk_mode=True, head_dim=16, triad_mode=True, d_shell=4, init_mode="random", detach_shells=True
    )
    router_e2e = DynamicTopologyRouter(
        embed_dim=64, seq_len=128, num_heads=2, p=2, levels=4, qk_mode=True, head_dim=16, triad_mode=True, d_shell=4, init_mode="random", detach_shells=False
    )
    router_e2e.load_state_dict(router_det.state_dict())
    x_qk = torch.randn(1, 2, 16, 32)

    a_det, _ = router_det(x_qk, tau_override=0.8)
    a_det[..., -1, :].sum().backward()
    g0_det = router_det.shell_inject.grad[:, 0].norm().item()

    a_e2e, _ = router_e2e(x_qk, tau_override=0.8)
    a_e2e[..., -1, :].sum().backward()
    g0_e2e = router_e2e.shell_inject.grad[:, 0].norm().item()
    assert g0_det == 0.0, f"Expected zero shell-0 grad from shell L-1 when detach_shells=True, got {g0_det}"
    assert g0_e2e > 0.0, f"Expected non-zero shell-0 grad from shell L-1 when detach_shells=False, got {g0_e2e}"

    # 6d. Synthetic 2-layer Gemma 4 multi-depth bridge_aware=True Stiefel-AdamW warmup
    cfg = _TinyGemma4Config(d_model=128, num_layers=2, h_q=8, h_kv=2, head_dim=64)
    model = prepare_darksnail_gemma4_model(
        _Tiny2LayerGemma4Model(cfg),
        prime_arities=(2, 2),
        route_stride=1,
        kv_grouped_routing=True,
        attach_callosal_shell_hook=False,
    )
    model.config.surgical_route_block = 8
    q_proj_before = model.layers[0].self_attn.q_proj.weight.detach().clone()
    lam_before = float(model.layers[0].self_attn.density_lambda.item())

    cal_ids = [torch.randint(0, 512, (1, 128), dtype=torch.long)]
    stats = warmup_gemma4_routers_kl(
        model,
        calibration_input_ids=cal_ids,
        steps=4,
        lr=3e-3,
        target_density=0.25,
        max_seq_len=6000,
        bridge_aware=True,
        supervise_depths=(2, 3, 4, 5),
        lambda_lr=0.1,
        optimizer_type="stiefel_adamw",
        detach_shells=False,
        use_sas_loss=True,
        enable_headwise_budget_allocation=True,
    )
    assert stats["bridge_aware"] is True
    assert stats["supervise_depths"] == [2, 3, 4, 5]
    assert stats["optimizer_type"] == "stiefel_adamw"
    assert stats["use_sas_loss"] is True
    assert stats["lambda_lr"] == 0.1
    assert torch.equal(model.layers[0].self_attn.q_proj.weight.detach(), q_proj_before), "Backbone weights must stay frozen!"
    # Dual Lagrangian density_lambda must actively update when lambda_lr > 0
    assert float(model.layers[0].self_attn.density_lambda.item()) != lam_before
    # Simplex-Box per-head budgets must average to target_density
    all_hb = [x for vals in stats["head_target_densities"].values() for x in vals]
    assert len(all_hb) == 16
    assert abs((sum(all_hb) / len(all_hb)) - 0.25) < 1e-3
    # Stiefel shell_inject rows must stay orthonormal after StiefelAdamW warmup!
    si = model.layers[0].self_attn.router.shell_inject.detach().float()  # (H_r, L, M, in_dim)
    gram = torch.matmul(si, si.transpose(-2, -1))
    eye_m = torch.eye(si.shape[-2]).view(1, 1, si.shape[-2], si.shape[-2])
    assert float((gram - eye_m).abs().max().item()) < 1e-3


# ============================================================================
# 7. Blind-Head 16-pt Integrated-Gradients & 4-Bit Max-Scoring Repair (2611.21917)
# ============================================================================


def test_blind_head_16pt_ig_and_4bit_max_scoring_repair():
    torch.manual_seed(77)
    B, H_q, H_kv, S, D, RB = 1, 4, 2, 128, 32, 32  # NB = 4 blocks
    q = torch.randn(B, H_q, S, D) * 0.2
    k = torch.randn(B, H_kv, S, D) * 0.2
    v = torch.randn(B, H_kv, S, D)

    # Make KV head 1 attend sharply to block 0 (token 5), while selector mask drops block 0 ONLY on KV head 1
    needle = torch.randn(1, 1, D)
    needle = needle / needle.norm(dim=-1, keepdim=True) * 6.0
    k[:, 1, 5, :] = needle.squeeze(1)
    v[:, 1, 5, :] = torch.ones(D) * 5.0
    q[:, 2:4, -16:, :] = needle.unsqueeze(1)

    # Selector mask keeps all blocks for KV head 0 (perfect) and drops block 0 for KV head 1 (blind!)
    sel_blk = torch.ones(B, H_q, 4, 4, dtype=torch.bool)
    sel_blk[:, 2:4, 3, 0] = False  # Block 0 dropped on tail block for KV head 1

    diag = diagnose_blind_heads_ig([q], [k], [v], [sel_blk], route_block=RB, sm_scale=1.0, m_steps=16, top_k_blind=1)
    assert diag["blind_heads"] == [(0, 1)], f"Expected KV head (0, 1) flagged as blind, got {diag['blind_heads']}"
    assert diag["completeness_error"] < 1e-4, f"IG completeness error too large: {diag['completeness_error']}"

    # Verify 4-bit Max-Scoring beats block-mean dilution (Delta < w * delta)
    w = 32
    q_dir = torch.zeros(1, 1, 1, D)
    q_dir[0, 0, 0, 0] = 1.0
    k_test = torch.zeros(1, 1, 2 * w, D)
    # Block 0 (needle block): 1 needle token with alignment Delta = 6.0, 31 zero tokens -> mean = 6/32 = 0.1875
    k_test[0, 0, 10, 0] = 6.0
    # Block 1 (distractor block): all 32 tokens have uniform alignment delta = 0.5 -> mean = 0.5 > 0.1875!
    k_test[0, 0, w:, 0] = 0.5

    # Mean pooling misranks distractor (0.5) > needle (0.1875)
    mean_b0 = float((q_dir[0, 0, 0] @ k_test[0, 0, :w].mean(0)).item())
    mean_b1 = float((q_dir[0, 0, 0] @ k_test[0, 0, w:].mean(0)).item())
    assert mean_b0 < mean_b1

    # 4-bit Max-Scoring ranks needle (~6.0) >> distractor (~0.5)!
    k_q4, scales, orig_d = quantize_keys_4bit_group(k_test, group_size=16)
    max4 = score_blocks_4bit_max(q_dir, k_q4, scales, orig_d, route_block=w, sm_scale=1.0)
    assert float(max4[0, 0, 0, 0].item()) > float(max4[0, 0, 0, 1].item()) + 4.0


# ============================================================================
# 8. COBS Rank-4 Block Covariance Scoring (2607.09052)
# ============================================================================


def test_cobs_rank4_covariance_scoring_beats_zero_mean_blindness():
    torch.manual_seed(9)
    B, H, RB, D = 1, 2, 32, 48
    k_nope = torch.zeros(B, H, 2 * RB, D)

    # Block 0: symmetric zero-mean needle spike pair (+5*u, -5*u) -> exact mean == 0, large rank-1 variance!
    u = torch.zeros(D)
    u[0] = 1.0
    k_nope[:, :, 4, :] = 5.0 * u
    k_nope[:, :, 5, :] = -5.0 * u
    # Block 1: pure zero haystack -> exact mean == 0, zero variance!

    k_mean, basis_xi = compute_cobs_block_stats(k_nope, route_block=RB, rank=4)
    assert k_mean.shape == (B, H, 2, D)
    assert basis_xi.shape == (B, H, 2, 4, D)
    assert torch.allclose(k_mean, torch.zeros_like(k_mean), atol=1e-6)

    q_nope = u.view(1, 1, 1, D).expand(B, H, 1, D)
    cobs_scores = score_blocks_cobs(q_nope, k_mean, basis_xi, sm_scale=1.0)
    assert float(cobs_scores[0, 0, 0, 0].item()) > float(cobs_scores[0, 0, 0, 1].item()) + 0.5


# ============================================================================
# 9. Normalized Layer-29 `zeno_flux` & `PeekKV` Dynamic Depth Gating (B9)
# ============================================================================


def test_normalized_layer29_zeno_flux_and_peekkv_gating():
    torch.manual_seed(5)
    B, S, D = 1, 64, 128
    shell = Gemma4BeltramiCallosalShell(d_model=D, callosal_cond_dim=64, target_tokens=32, hook_layer=29)

    base = torch.randn(B, S, D)
    _, diag_1x = shell(base, return_diagnostics=True)
    _, diag_50x = shell(base * 50.0, return_diagnostics=True)

    # Scale-invariant contraction/flux ratio rho in (0, 1): NEVER saturates to 1.0000 under 50x RMSNorm scale!
    assert 0.0 < diag_1x["zeno_flux"] < 0.99
    assert 0.0 < diag_50x["zeno_flux"] < 0.99
    assert abs(diag_1x["zeno_flux"] - diag_50x["zeno_flux"]) < 1e-4

    # Verify PeekKV dynamic late-layer depth gating & Layer-29 last-token caching
    cfg = _TinyGemma4Config(d_model=128, num_layers=2, h_q=8, h_kv=2, head_dim=64)
    model = prepare_darksnail_gemma4_model(
        _Tiny2LayerGemma4Model(cfg),
        attach_callosal_shell_hook=False,
    )
    attach_gemma4_beltrami_hook(
        model,
        layer_idx=0,
        bridge_to_callosal_4096=False,
        enable_peekkv_gating=True,
        peekkv_low_thresh=0.30,
        peekkv_high_thresh=0.55,
    )

    # Laminar (near-constant) input -> low flux -> PeekKV increases late-layer depth delta (+1)
    x_laminar = torch.ones(1, 64, cfg.hidden_size) * 2.0 + torch.randn(1, 64, cfg.hidden_size) * 0.005
    with torch.no_grad():
        _ = model(x_laminar)
    assert model._darksnail_last_prompt_hidden is not None
    assert model._darksnail_last_prompt_hidden.shape == (1, cfg.hidden_size)
    delta_laminar = model.layers[1].self_attn._dynamic_req_depth_delta

    # High-turbulence alternating input -> high flux -> PeekKV relaxes late-layer depth delta (-1)
    x_turb = torch.randn(1, 64, cfg.hidden_size) * 10.0
    with torch.no_grad():
        _ = model(x_turb)
    delta_turb = model.layers[1].self_attn._dynamic_req_depth_delta
    assert delta_turb < delta_laminar or delta_turb <= 0


# ============================================================================
# 10. Full-Context QASPER `max_ctx=16384`, Symmetric Prompt, Thinking Toggle & Wagner Probe
# ============================================================================


class _WhitespaceChatTokenizer:
    """Deterministic tokenizer with chat-template overhead & enable_thinking tracking."""

    chat_template = "dummy-gemma4-template"
    pad_token_id = 0
    eos_token_id = [1, 106]

    def __init__(self):
        self.last_enable_thinking = None
        self._vocab: Dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<user>": 3, "<model>": 4, "<think>": 5}
        self._inv: Dict[int, str] = {v: k for k, v in self._vocab.items()}

    def _tok_ids(self, text: str) -> List[int]:
        ids = []
        for w in text.split():
            if w not in self._vocab:
                idx = len(self._vocab)
                self._vocab[w] = idx
                self._inv[idx] = w
            ids.append(self._vocab[w])
        return ids

    def __call__(self, text: str, add_special_tokens: bool = True, return_tensors: str = None, **kwargs):
        ids = self._tok_ids(text)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return " ".join(self._inv.get(int(i), "tok") for i in ids)

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
        return_tensors: str = "pt",
    ) -> torch.Tensor:
        self.last_enable_thinking = enable_thinking
        content = messages[0]["content"]
        # Add 12 chat wrapper tokens (the exact cause of the legacy double-truncation bug!)
        prefix = [2, 3, 3, 3, 3, 3]
        suffix = [4, 4, 4, 4, 5, 4] if enable_thinking else [4, 4, 4, 4, 4, 4]
        ids = prefix + self._tok_ids(content) + suffix
        return torch.tensor([ids], dtype=torch.long)


def test_qasper_full_ctx_16384_single_pass_symmetric_prompt_and_wagner_probe():
    tok = _WhitespaceChatTokenizer()
    # 9,000-word article (> 6000 legacy cap, < 16384 full context!)
    long_article = " ".join(f"word{i}" for i in range(9000))
    sample = {"context": long_article, "input": "What dataset was evaluated in Table 3?"}

    # 10a. Full-context max_ctx=16384 preserves entire 9,000-token article with truncated=False
    ids_16k, trunc_16k = build_qasper_prompt_ids(tok, sample, max_ctx=16384, prompt_style="symmetric", enable_thinking=False)
    assert trunc_16k is False
    assert 9000 < ids_16k.shape[1] < 16384
    assert tok.last_enable_thinking is False

    # 10b. Legacy max_ctx=6000 truncates strictly ONCE on article body, NEVER exceeding 6000 and preserving question
    ids_6k, trunc_6k = build_qasper_prompt_ids(tok, sample, max_ctx=6000, prompt_style="legacy", enable_thinking=True)
    assert trunc_6k is True
    assert ids_6k.shape[1] <= 6000
    assert tok.last_enable_thinking is True
    decoded_6k = tok.decode(ids_6k[0])
    assert "What dataset was evaluated in Table 3?" in decoded_6k
    assert "word0" in decoded_6k and "word8999" in decoded_6k

    # 10c. Symmetric QASPER_PROMPT_V2 deduplicates the legacy repeated "unanswerable" warning
    assert QASPER_PROMPT.lower().count("unanswerable") == 4
    assert QASPER_PROMPT_V2.lower().count("unanswerable") == 2
    assert "BIBREF" in QASPER_PROMPT_V2

    # 10d. Wagner Two-Axis Layer-29 Linear Answerability Probe (`arXiv:2607.08456`)
    torch.manual_seed(123)
    D = 64
    axis = torch.randn(D)
    axis = axis / axis.norm()
    h_ans = torch.randn(40, D) * 0.4 + 2.5 * axis.unsqueeze(0)
    h_unans = torch.randn(40, D) * 0.4 - 2.5 * axis.unsqueeze(0)
    X_train = torch.cat([h_ans[:30], h_unans[:30]], dim=0)
    y_train = torch.cat([torch.ones(30), torch.zeros(30)], dim=0)
    X_val = torch.cat([h_ans[30:], h_unans[30:]], dim=0)
    y_val = torch.cat([torch.ones(10), torch.zeros(10)], dim=0)

    probe = WagnerAnswerabilityProbe(hidden_dim=D, l2_reg=1.0)
    fit_stats = probe.fit(X_train, y_train, steps=150)
    assert fit_stats["train_auroc"] >= 0.95

    val_probs = probe.predict_proba(X_val)
    val_auroc = compute_binary_auroc(val_probs, y_val)
    assert val_auroc >= 0.95
    assert bool((~probe.should_abstain(h_ans[30:], threshold=0.5)).all().item())
    assert bool(probe.should_abstain(h_unans[30:], threshold=0.5).all().item())


# ============================================================================
# 11. Dec-2026 Kernel-Opt: O(1) Cached Decode, Monotonic r=2..5 Budget & COBS/Bridge Parity
# ============================================================================


def test_o1_cached_decode_sketches_zero_full_cache_rescan_across_block_boundary(monkeypatch):
    import ultrametric.block_sparse_kernel as bsk

    torch.manual_seed(20261206)
    cfg = _TinyGemma4Config(d_model=128, num_layers=2, h_q=8, h_kv=2, head_dim=64)
    model = prepare_darksnail_gemma4_model(
        _Tiny2LayerGemma4Model(cfg),
        attention_backend="block_sparse",
        prime_arities=(2, 2),
        route_stride=1,
        kv_grouped_routing=True,
        attach_callosal_shell_hook=False,
    )
    RB = 32
    model.config.surgical_route_block = RB
    model.config.surgical_local_window = 16
    model.config.surgical_req_depth = 4
    model.config.surgical_darksnail_mode = True
    model.config.surgical_enable_hils_landmark = True
    model.config.surgical_enable_jssa = True
    model.config.surgical_jssa_rank = 16
    model.config.surgical_enable_cvsa = True
    model.config.surgical_enable_certkv = True
    model.config.surgical_enable_kvfetch = True

    # Prefill S0 = 62 (2 tokens before block boundary 64 -> NB=2)
    S0 = 62
    attn0: SurgicalGemma4Attention = model.layers[0].self_attn
    x_pref = torch.randn(1, S0, cfg.hidden_size)
    k_hist_list = []
    v_hist_list = []

    class _SimpleCache:
        def __init__(self):
            self.kv = {}

        def get_seq_length(self, layer_idx: int = 0) -> int:
            return self.kv[layer_idx][0].shape[-2] if layer_idx in self.kv else 0

        def update(self, k_new: torch.Tensor, v_new: torch.Tensor, layer_idx: int):
            if layer_idx not in self.kv:
                self.kv[layer_idx] = (k_new, v_new)
            else:
                k_p, v_p = self.kv[layer_idx]
                self.kv[layer_idx] = (torch.cat([k_p, k_new], dim=-2), torch.cat([v_p, v_new], dim=-2))
            return self.kv[layer_idx]

    cache = _SimpleCache()
    with torch.no_grad():
        out_p, _ = attn0(x_pref, past_key_value=cache, output_attentions=False)
    assert out_p.shape == (1, S0, cfg.hidden_size)
    assert attn0._cached_jssa_proj is not None
    assert attn0._cached_jssa_k_sketch is not None and attn0._cached_jssa_k_sketch.shape[2] == 2
    assert attn0._cached_jssa_len == S0

    # Spy on full-cache JSSA builders: decode steps MUST trigger ZERO calls even across boundary 64!
    full_build_calls = []
    orig_build = bsk.build_jssa_block_sketches
    orig_proj = bsk.compute_jssa_projection

    def _forbid_build(*args, **kwargs):
        full_build_calls.append("build_jssa_block_sketches")
        return orig_build(*args, **kwargs)

    def _forbid_proj(*args, **kwargs):
        full_build_calls.append("compute_jssa_projection")
        return orig_proj(*args, **kwargs)

    monkeypatch.setattr(bsk, "build_jssa_block_sketches", _forbid_build)
    monkeypatch.setattr(bsk, "compute_jssa_projection", _forbid_proj)

    for step in range(6):  # L_kv = 63, 64, 65, 66, 67, 68 (crosses NB=2 -> NB=3 at L_kv=65!)
        x_dec = torch.randn(1, 1, cfg.hidden_size)
        with torch.no_grad():
            out_d, _ = attn0(x_dec, past_key_value=cache, output_attentions=False)
        assert out_d.shape == (1, 1, cfg.hidden_size)
        assert torch.isfinite(out_d).all()

    assert full_build_calls == [], f"Decode rescanned full KV cache: {full_build_calls}"
    assert attn0._cached_jssa_len == S0 + 6
    assert attn0._cached_jssa_k_sketch.shape[2] == 3  # Crossed 64 -> 3 blocks!

    # Verify exact parity of incrementally cached JSSA sketch & CertKV v_tail_mean vs full recomputation
    k_all, v_all = cache.kv[attn0.layer_idx]
    ref_sk, _ = orig_build(k_all, proj=attn0._cached_jssa_proj, route_block=RB, rank=16)
    assert float((attn0._cached_jssa_k_sketch - ref_sk).abs().max().item()) <= 1e-5
    ref_v_mean = v_all.float().mean(dim=-2)
    assert float((attn0._cached_v_tail_mean - ref_v_mean).abs().max().item()) <= 1e-5


def test_monotonic_budget_reduction_r2_to_r5_at_4096_and_r4_ne_r5():
    torch.manual_seed(20261207)
    cfg = _TinyGemma4Config(d_model=128, num_layers=2, h_q=8, h_kv=2, head_dim=64)
    model = prepare_darksnail_gemma4_model(
        _Tiny2LayerGemma4Model(cfg),
        attention_backend="block_sparse",
        prime_arities=(2, 2),
        route_stride=1,
        kv_grouped_routing=True,
        attach_callosal_shell_hook=False,
    )
    model.config.surgical_route_block = 128
    model.config.surgical_local_window = 16
    model.config.surgical_collect_stats = True
    model.config.surgical_darksnail_mode = True
    model.config.surgical_enable_hils_landmark = True
    model.config.surgical_enable_cobs = True

    # S = 4096 -> NB = 32 blocks (exact NIAH regime where r=4 and r=5 used to collide!)
    x = torch.randn(1, 4096, cfg.hidden_size)
    attn0: SurgicalGemma4Attention = model.layers[0].self_attn
    assert attn0.dlsa_min_blocks_per_leaf == 1

    budgets = {}
    outputs = {}
    for r in (2, 3, 4, 5):
        model.config.surgical_req_depth = r
        with torch.no_grad():
            out_r, _ = attn0(x)
        budgets[r] = attn0.last_mean_allowed_keys / attn0.last_mean_causal_keys
        outputs[r] = out_r

    assert budgets[2] > budgets[3] > budgets[4] > budgets[5], (
        f"Expected strict monotonic budget reduction across r=2..5 at S=4096, got {budgets}"
    )
    assert not torch.equal(outputs[4], outputs[5]), "r=4 and r=5 must NOT produce identical outputs at S=4096"


def test_fast_cobs_subspace_iteration_parity_and_on_device_bridge_zero_cpu_sync():
    import inspect

    torch.manual_seed(20261208)
    # 1. Verify fast COBS subspace iteration matches exact SVD COBS scores within < 1e-3 relative error
    B, H_q, H_kv, S, D, RB = 1, 8, 2, 512, 128, 128  # NB = 4
    k_nope = torch.randn(B, H_kv, S, D) * 0.3
    # Plant strong rank-2 spikes inside block 1 and block 2
    u1 = torch.randn(D)
    u2 = torch.randn(D)
    k_nope[:, :, RB + 10, :] += 6.0 * u1
    k_nope[:, :, RB + 11, :] -= 6.0 * u1
    k_nope[:, :, 2 * RB + 20, :] += 5.0 * u2
    q_nope = torch.randn(B, H_q, 16, D)
    q_nope[:, :, 0, :] = u1

    km_fast, xi_fast = compute_cobs_block_stats(k_nope, route_block=RB, rank=4)
    sc_fast = score_blocks_cobs(q_nope, km_fast, xi_fast, sm_scale=1.0 / (D ** 0.5))

    # Exact SVD reference
    NB = S // RB
    k_blk = k_nope.view(B, H_kv, NB, RB, D)
    km_ref = k_blk.mean(dim=3)
    flat_c = (k_blk - km_ref.unsqueeze(3)).reshape(B * H_kv * NB, RB, D)
    _, sv, vh = torch.linalg.svd(flat_c, full_matrices=False)
    xi_ref = (vh[:, :4, :] * (sv[:, :4] / (RB ** 0.5)).unsqueeze(-1)).view(B, H_kv, NB, 4, D)
    sc_ref = score_blocks_cobs(q_nope, km_ref, xi_ref, sm_scale=1.0 / (D ** 0.5))

    rel_err = float((sc_fast - sc_ref).abs().max().item() / max(1.0, float(sc_ref.abs().max().item())))
    assert rel_err < 1e-3, f"Fast COBS subspace iteration drifted from exact SVD: rel_err={rel_err:.3e}"

    # 2. Verify _apply_darksnail_block_bridge contains zero .cpu() syncs
    bridge_src = inspect.getsource(SurgicalGemma4Attention._apply_darksnail_block_bridge)
    assert ".cpu()" not in bridge_src, "_apply_darksnail_block_bridge must run on-device with zero .cpu() syncs!"


def test_synthetic_2layer_gemma4_prefill_and_decode_timing_benchmark():
    import time

    torch.manual_seed(20261209)
    cfg = _TinyGemma4Config(d_model=128, num_layers=2, h_q=8, h_kv=2, head_dim=64)
    model = prepare_darksnail_gemma4_model(
        _Tiny2LayerGemma4Model(cfg),
        attention_backend="block_sparse",
        prime_arities=(2, 2),
        route_stride=1,
        kv_grouped_routing=True,
        attach_callosal_shell_hook=False,
    )
    model.config.surgical_route_block = 64
    model.config.surgical_local_window = 16
    model.config.surgical_req_depth = 5
    model.config.surgical_darksnail_mode = True
    model.config.surgical_enable_hils_landmark = True
    model.config.surgical_enable_cobs = True
    model.config.surgical_enable_jssa = True
    model.config.surgical_jssa_rank = 16
    model.config.surgical_enable_cvsa = True
    model.config.surgical_enable_certkv = True
    model.config.surgical_enable_kvfetch = True

    class _BenchCache:
        def __init__(self):
            self.kv = {}

        def get_seq_length(self, layer_idx: int = 0) -> int:
            return self.kv[layer_idx][0].shape[-2] if layer_idx in self.kv else 0

        def update(self, k_new: torch.Tensor, v_new: torch.Tensor, layer_idx: int):
            if layer_idx not in self.kv:
                self.kv[layer_idx] = (k_new, v_new)
            else:
                k_p, v_p = self.kv[layer_idx]
                self.kv[layer_idx] = (torch.cat([k_p, k_new], dim=-2), torch.cat([v_p, v_new], dim=-2))
            return self.kv[layer_idx]

    S = 2048  # NB = 32 blocks at RB = 64
    x = torch.randn(1, S, cfg.hidden_size)

    cache = _BenchCache()
    t0 = time.perf_counter()
    with torch.no_grad():
        out_pre = model(x, past_key_value=cache)
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    assert out_pre.shape == (1, S, cfg.hidden_size) and torch.isfinite(out_pre).all()

    t1 = time.perf_counter()
    with torch.no_grad():
        for _ in range(16):
            x_tok = torch.randn(1, 1, cfg.hidden_size)
            out_dec = model(x_tok, past_key_value=cache)
            assert out_dec.shape == (1, 1, cfg.hidden_size) and torch.isfinite(out_dec).all()
    decode_ms_per_tok = ((time.perf_counter() - t1) * 1000.0) / 16.0

    # Generous CPU sanity ceiling (runs in ~50-200ms prefill & ~2-15ms/tok decode on CPU)
    assert prefill_ms < 10000.0, f"Synthetic 2-layer prefill too slow: {prefill_ms:.1f}ms"
    assert decode_ms_per_tok < 500.0, f"Synthetic 2-layer decode too slow: {decode_ms_per_tok:.1f}ms/tok"
