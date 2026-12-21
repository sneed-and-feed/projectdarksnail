"""Unit tests for darksnail.auto_finetune (Track 3 Wave 1)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from darksnail.arc3_system2 import (
    ObservedTransition,
    parse_dsl_hypotheses,
    verify_hypothesis_retrodiction,
)
from darksnail.auto_finetune import (
    AutoTuneStepReceipt,
    CandidateCompletion,
    SparseCoAdaptationTuner,
    StiefelLoRAConfig,
    StiefelLoRALinear,
    StiefelLoRAStepManager,
    VerifierGatedAutoTuner,
    adapters_enabled,
    estimate_adapter_footprint,
    extract_stiefel_lora_state_dict,
    get_stiefel_lora_report,
    inject_stiefel_lora,
    iter_stiefel_lora_modules,
    load_stiefel_lora_adapter,
    remove_stiefel_lora,
    save_stiefel_lora_adapter,
)
from darksnail.gemma4 import SurgicalGemma4Attention


# ============================================================================
# Synthetic Backbones (Gemma-4-Style Heterogeneous + Llama-Style Homogeneous)
# ============================================================================


class _SimpleSelfAttn(nn.Module):
    """Lightweight causal attention block supporting sliding/global + optional k_eq_v."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        *,
        is_sliding: Optional[bool] = None,
        k_eq_v: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.k_eq_v = bool(k_eq_v)
        if is_sliding is not None:
            self.is_sliding = bool(is_sliding)
            self.layer_type = "sliding_attention" if is_sliding else "full_attention"

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = None if k_eq_v else nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        H, Dh = self.num_heads, self.head_dim
        q = self.q_proj(x).view(B, S, H, Dh).transpose(1, 2)
        k = self.k_proj(x).view(B, S, H, Dh).transpose(1, 2)
        v_lin = self.k_proj(x) if self.v_proj is None else self.v_proj(x)
        v = v_lin.view(B, S, H, Dh).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (Dh ** 0.5)
        causal = torch.triu(torch.ones((S, S), device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, S, D)
        return self.o_proj(out)


class _SimpleDecoderLayer(nn.Module):
    def __init__(self, d_model: int, self_attn: nn.Module):
        super().__init__()
        self.self_attn = self_attn
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2, bias=False),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.self_attn(self.norm1(x))
        if isinstance(attn_out, tuple):
            attn_out = attn_out[0]
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class _SyntheticLlamaCausalLM(nn.Module):
    """Homogeneous Llama-3.1-style CausalLM (`model.model.layers`)."""

    def __init__(self, vocab_size: int = 64, d_model: int = 32, num_layers: int = 2, seed: int = 42):
        super().__init__()
        torch.manual_seed(seed)
        self.config = SimpleNamespace(
            model_type="llama",
            hidden_size=d_model,
            num_hidden_layers=num_layers,
            vocab_size=vocab_size,
        )
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        layers = nn.ModuleList(
            [_SimpleDecoderLayer(d_model, _SimpleSelfAttn(d_model, num_heads=4)) for _ in range(num_layers)]
        )
        self.model = SimpleNamespace(layers=layers)
        # Register layers properly as a submodule so .parameters() / .named_modules() see them
        self.decoder_layers = layers
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False):
        h = self.embed_tokens(input_ids)
        hidden_states = [h] if output_hidden_states else None
        for layer in self.decoder_layers:
            h = layer(h)
            if hidden_states is not None:
                hidden_states.append(h)
        logits = self.lm_head(h)
        if output_hidden_states:
            return SimpleNamespace(logits=logits, hidden_states=tuple(hidden_states), last_hidden_state=h)
        return SimpleNamespace(logits=logits)


class _SyntheticGemma4CausalLM(nn.Module):
    """
    Heterogeneous 5:1 Local/Global Gemma-4-style CausalLM (`model.language_model.layers`)
    with `attention_k_eq_v=True` (`v_proj=None`) on the Global layer, optionally powered by
    the real `SurgicalGemma4Attention` from `darksnail.gemma4`.
    """

    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 32,
        use_surgical_global: bool = False,
        seed: int = 123,
    ):
        super().__init__()
        torch.manual_seed(seed)
        text_cfg = SimpleNamespace(
            model_type="gemma4_text",
            hidden_size=d_model,
            num_attention_heads=4,
            global_head_dim=16,
            head_dim=8,
            num_global_key_value_heads=2,
            num_key_value_heads=2,
            attention_k_eq_v=True,
            partial_rotary_factor=0.25,
            max_position_embeddings=256,
            rms_norm_eps=1e-6,
            surgical_tree_depth=3,
            surgical_p=2,
            surgical_prime_arities=[2, 2],
            surgical_qk_mode=True,
            surgical_triad_mode=True,
            surgical_d_shell=4,
            surgical_init_mode="haar_dct",
            surgical_local_window=2,
            surgical_route_block=4,
            surgical_req_depth=0,
            surgical_attention_backend="eager",
        )
        self.config = SimpleNamespace(model_type="gemma4", text_config=text_cfg)
        self.embed_tokens = nn.Embedding(vocab_size, d_model)

        layer_list = []
        # 5 Local sliding-window layers (indices 0..4) + 1 Global layer (index 5)
        for idx in range(6):
            is_global = idx == 5
            if is_global and use_surgical_global:
                attn = SurgicalGemma4Attention(
                    text_cfg,
                    layer_idx=idx,
                    head_dim_override=16,
                    num_heads_override=4,
                    num_kv_heads_override=2,
                    enable_global_hook=False,
                    prope_nope_routing=True,
                    skip_proj_init=False,
                )
            elif is_global:
                attn = _SimpleSelfAttn(d_model, num_heads=4, is_sliding=False, k_eq_v=True)
            else:
                attn = _SimpleSelfAttn(d_model, num_heads=4, is_sliding=True, k_eq_v=False)
            layer_list.append(_SimpleDecoderLayer(d_model, attn))

        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList(layer_list)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False):
        h = self.embed_tokens(input_ids)
        hidden_states = [h] if output_hidden_states else None
        for layer in self.language_model.layers:
            h = layer(h)
            if hidden_states is not None:
                hidden_states.append(h)
        logits = self.lm_head(h)
        if output_hidden_states:
            return SimpleNamespace(logits=logits, hidden_states=tuple(hidden_states), last_hidden_state=h)
        return SimpleNamespace(logits=logits)


class _Mock4BitLinear(nn.Module):
    """Mimics bitsandbytes `Linear4bit` where `.weight` is packed `(N, 1)` uint8."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_parameter(
            "weight",
            nn.Parameter(torch.zeros((in_features * out_features // 2, 1), dtype=torch.uint8), requires_grad=False),
        )
        self.register_buffer("_dequant_w", torch.randn(out_features, in_features) * 0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self._dequant_w.to(dtype=x.dtype, device=x.device))


def _snapshot_base_weights(model: nn.Module) -> dict[str, torch.Tensor]:
    snap = {}
    for name, param in model.named_parameters():
        if not name.endswith(".lora_A") and not name.endswith(".lora_B"):
            snap[name] = param.detach().clone()
    return snap


def _build_arc3_transitions() -> list[ObservedTransition]:
    """
    Creates realistic 8x8 2D grid transitions where:
      - Color 2 has EXACTLY 4 pixels in every frame (`@fluent(color=2, op=conserved)` => 100% verified).
      - Color 3 increases on every action-1 step (`@fluent(color=3, op=delta_pos)` => 100% verified).
      - Action 1 always produces a grid change (`delta_pixels > 0`) when color 2 > 0
        (`@latch_guard(action=1, require_color=2, op=gt, value=0, effect=change)` => 100% verified).
    """
    transitions = []
    for step in range(3):
        prev_grid = np.zeros((8, 8), dtype=np.int32)
        prev_grid[0:2, 0:2] = 2  # 4 pixels of color 2 (conserved)
        prev_grid[4, : step + 1] = 3  # step+1 pixels of color 3

        next_grid = prev_grid.copy()
        next_grid[4, step + 1] = 3  # +1 pixel of color 3 on action 1

        transitions.append(
            ObservedTransition(
                prev_hash=f"h_{step}",
                action_key=1,
                next_hash=f"h_{step + 1}",
                prev_frame=prev_grid,
                next_frame=next_grid,
                delta_pixels=1,
                color_deltas={0: -1, 2: 0, 3: 1},
                reset_occurred=False,
                level_advanced=False,
            )
        )
    return transitions


# ============================================================================
# Tests
# ============================================================================


def test_step0_homotopy_gemma4_and_llama_and_4bit_compat():
    """Exact Step-0 System-1 homotopy (`max_abs_diff == 0.0`) on Gemma-4, Llama, and 4-bit layers."""
    x_ids = torch.randint(0, 64, (2, 12))

    # 1. Gemma-4 heterogeneous model (with SurgicalGemma4Attention + k_eq_v=True)
    gemma = _SyntheticGemma4CausalLM(use_surgical_global=True, seed=101)
    gemma.eval()
    with torch.no_grad():
        base_gemma_logits = gemma(x_ids).logits.clone()

    cfg_gemma = StiefelLoRAConfig(
        rank=8,
        alpha=16.0,
        target_modules=("q_proj", "k_proj", "o_proj"),
        only_global_layers=True,
        skip_k_eq_v_k_proj=True,
    )
    inject_stiefel_lora(gemma, cfg_gemma)
    with torch.no_grad():
        lora_gemma_logits = gemma(x_ids).logits
    assert float((lora_gemma_logits - base_gemma_logits).abs().max().item()) == 0.0

    # 2. Llama homogeneous model
    llama = _SyntheticLlamaCausalLM(seed=202)
    llama.eval()
    with torch.no_grad():
        base_llama_logits = llama(x_ids).logits.clone()

    cfg_llama = StiefelLoRAConfig(
        rank=4,
        alpha=8.0,
        target_modules=("q_proj", "o_proj"),
        only_global_layers=True,
    )
    inject_stiefel_lora(llama, cfg_llama)
    assert len(list(iter_stiefel_lora_modules(llama))) == 4  # 2 layers * (q_proj, o_proj)
    with torch.no_grad():
        lora_llama_logits = llama(x_ids).logits
    assert float((lora_llama_logits - base_llama_logits).abs().max().item()) == 0.0

    # 3. 4-bit bitsandbytes-style layer + bfloat16 activation safety
    q4 = _Mock4BitLinear(in_features=32, out_features=48)
    wrapped_q4 = StiefelLoRALinear(q4, rank=8, alpha=16.0, adapter_dtype="float32")
    x_bf16 = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    with torch.no_grad():
        y_base = q4(x_bf16)
        y_lora = wrapped_q4(x_bf16)
    assert y_lora.dtype == torch.bfloat16
    assert float((y_lora - y_base).abs().max().item()) == 0.0
    assert wrapped_q4.stiefel_orthogonality_error() <= 1e-5


def test_skip_k_eq_v_k_proj_and_remove_stiefel_lora():
    """`skip_k_eq_v_k_proj=True` skips `k_proj` on Global layers while wrapping `q_proj` and `o_proj`."""
    gemma = _SyntheticGemma4CausalLM(use_surgical_global=False, seed=7)
    cfg = StiefelLoRAConfig(
        rank=4,
        alpha=8.0,
        target_modules=("q_proj", "k_proj", "o_proj"),
        only_global_layers=True,
        skip_k_eq_v_k_proj=True,
    )
    inject_stiefel_lora(gemma, cfg)

    # Local layers 0..4 must remain untouched
    for idx in range(5):
        attn = gemma.language_model.layers[idx].self_attn
        assert not isinstance(attn.q_proj, StiefelLoRALinear)
        assert not isinstance(attn.k_proj, StiefelLoRALinear)
        assert not isinstance(attn.o_proj, StiefelLoRALinear)

    # Global layer 5 must wrap q_proj and o_proj, and SKIP k_proj
    global_attn = gemma.language_model.layers[5].self_attn
    assert global_attn.v_proj is None
    assert isinstance(global_attn.q_proj, StiefelLoRALinear)
    assert isinstance(global_attn.o_proj, StiefelLoRALinear)
    assert not isinstance(global_attn.k_proj, StiefelLoRALinear)

    report = get_stiefel_lora_report(gemma)
    assert report["num_adapter_modules"] == 2
    assert any("k_proj" in name and reason == "attention_k_eq_v" for name, reason in report["skipped_modules"])

    # Removal cleanly restores original Linear modules
    remove_stiefel_lora(gemma)
    assert len(list(iter_stiefel_lora_modules(gemma))) == 0
    assert isinstance(global_attn.q_proj, nn.Linear)
    assert isinstance(global_attn.o_proj, nn.Linear)

    # When skip_k_eq_v_k_proj=False, k_proj IS wrapped
    cfg_with_k = StiefelLoRAConfig(
        rank=4,
        alpha=8.0,
        target_modules=("q_proj", "k_proj", "o_proj"),
        only_global_layers=True,
        skip_k_eq_v_k_proj=False,
    )
    inject_stiefel_lora(gemma, cfg_with_k)
    assert isinstance(gemma.language_model.layers[5].self_attn.k_proj, StiefelLoRALinear)


def test_stiefel_orthonormality_maintained_over_20_steps_and_adapters_disabled():
    """Maintains `||A A^T - I_r||_F <= 1e-5` across 20 steps and `adapters_enabled(False)` == 0.0 diff."""
    model = _SyntheticLlamaCausalLM(vocab_size=48, d_model=32, num_layers=2, seed=55)
    model.eval()
    x_ids = torch.randint(0, 48, (2, 10))
    targets = torch.randint(0, 48, (2, 10))

    with torch.no_grad():
        unfitted_logits = model(x_ids).logits.clone()

    inject_stiefel_lora(
        model,
        StiefelLoRAConfig(rank=6, alpha=12.0, target_modules=("q_proj", "o_proj")),
    )
    base_snap = _snapshot_base_weights(model)
    initial_a = {name: mod.lora_A.detach().clone() for name, mod in iter_stiefel_lora_modules(model)}

    step_mgr = StiefelLoRAStepManager(
        model, lr=2e-2, lr_a=5e-2, landing_lambda=1.0 / 3.0, max_grad_norm=2.0
    )

    for _ in range(20):
        step_mgr.zero_grad()
        logits = model(x_ids).logits
        loss = F.cross_entropy(logits.view(-1, 48), targets.view(-1))
        loss.backward()
        stats = step_mgr.step()
        assert stats["max_stiefel_error"] <= 1e-5

    # Confirm both A and B actually moved from initialization
    a_moved = any(
        float((mod.lora_A.detach() - initial_a[name]).abs().max().item()) > 1e-4
        for name, mod in iter_stiefel_lora_modules(model)
    )
    assert a_moved

    # Base weights remain 0.0 unchanged
    for name, orig in base_snap.items():
        cur = dict(model.named_parameters())[name]
        assert float((cur - orig).abs().max().item()) == 0.0

    # Adapters enabled differs from unfitted; adapters disabled matches unfitted to exact 0.0
    with torch.no_grad(), adapters_enabled(model, True):
        fitted_logits = model(x_ids).logits
    assert float((fitted_logits - unfitted_logits).abs().max().item()) > 1e-3

    with torch.no_grad(), adapters_enabled(model, False):
        disabled_logits = model(x_ids).logits
    assert float((disabled_logits - unfitted_logits).abs().max().item()) == 0.0


def test_verifier_gated_auto_tuner_real_arc3_integration_and_rollback():
    """
    End-to-end test of `VerifierGatedAutoTuner` with real `ObservedTransition`,
    `parse_dsl_hypotheses`, and `verify_hypothesis_retrodiction` from `darksnail.arc3_system2`.
    """
    transitions = _build_arc3_transitions()
    good_text = (
        "@fluent(color=2, op=conserved) "
        "@fluent(color=3, op=delta_pos) "
        "@latch_guard(action=1, require_color=2, op=gt, value=0, effect=change)"
    )
    bad_text = "@fluent(color=3, op=conserved) @fluent(color=2, op=delta_pos)"
    unparseable_text = "I think maybe go left without any DSL rule."

    # Sanity-check direct integration with arc3_system2 verifier
    good_rules = parse_dsl_hypotheses(good_text)
    assert len(good_rules) == 3
    for r in good_rules:
        ok, acc, sup = verify_hypothesis_retrodiction(r, transitions, strict_retrodiction=True)
        assert ok and acc == 1.0 and sup == 3

    model = _SyntheticLlamaCausalLM(vocab_size=64, d_model=32, num_layers=2, seed=303)
    inject_stiefel_lora(model, StiefelLoRAConfig(rank=6, alpha=12.0, target_modules=("q_proj", "o_proj")))
    base_snap = _snapshot_base_weights(model)

    tuner = VerifierGatedAutoTuner(
        model,
        lr=3e-2,
        lr_a=3e-2,
        held_out_game_ids=("arc3_secret_09",),
    )

    prompt_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    good_comp_ids = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.long)
    bad_comp_ids = torch.tensor([20, 21, 22, 23], dtype=torch.long)

    # 1. All-rejected batch (false DSL + unparseable + leakage-tagged + low vision margin) => ZERO update!
    bad_batch = [
        CandidateCompletion(prompt_ids, bad_comp_ids, bad_text, transitions, vision_margin=0.5, source_tag="synthetic"),
        CandidateCompletion(prompt_ids, bad_comp_ids, unparseable_text, transitions, vision_margin=0.5, source_tag="synthetic"),
        CandidateCompletion(prompt_ids, good_comp_ids, good_text, transitions, vision_margin=0.5, source_tag="arc3_eval"),
        CandidateCompletion(
            prompt_ids, good_comp_ids, good_text, transitions, vision_margin=0.5, source_tag="synthetic", game_id="arc3_secret_09"
        ),
        CandidateCompletion(prompt_ids, good_comp_ids, good_text, transitions, vision_margin=0.01, source_tag="synthetic"),
    ]
    pre_adapters = extract_stiefel_lora_state_dict(model)
    r_bad: AutoTuneStepReceipt = tuner.tune_step(bad_batch, min_vision_margin=0.1)
    assert not r_bad.updated
    assert not r_bad.rolled_back
    assert r_bad.num_accepted == 0
    assert r_bad.num_leakage_blocked == 2
    post_adapters = extract_stiefel_lora_state_dict(model)
    for k, v in pre_adapters.items():
        assert float((post_adapters[k] - v).abs().max().item()) == 0.0

    # 2. Mixed batch with 1 verified winner + 1 false rule => accepts only winner and reduces loss
    good_cand = CandidateCompletion(
        prompt_ids=prompt_ids,
        completion_ids=good_comp_ids,
        completion_text=good_text,
        transitions=transitions,
        vision_margin=0.45,
        source_tag="synthetic_train",
    )
    false_cand = CandidateCompletion(
        prompt_ids=prompt_ids,
        completion_ids=bad_comp_ids,
        completion_text=bad_text,
        transitions=transitions,
        vision_margin=0.45,
        source_tag="synthetic_train",
    )

    losses = []
    for _ in range(10):
        rec = tuner.tune_step([good_cand, false_cand], beta_kl=0.02, min_vision_margin=0.1)
        assert rec.updated
        assert not rec.rolled_back
        assert rec.num_accepted == 1
        assert rec.num_rejected == 1
        assert rec.max_stiefel_error <= 1e-5
        losses.append(rec.nll_loss)

    assert losses[-1] < losses[0] * 0.75

    # Base weights remain strictly 0.0 unchanged
    for name, orig in base_snap.items():
        cur = dict(model.named_parameters())[name]
        assert float((cur - orig).abs().max().item()) == 0.0

    # 3. Automatic non-regression rollback triggers cleanly when validation batch degrades
    # Build an adversarial validation sequence with the exact same prompt prefix predicting
    # completely opposite tokens, so fitting `good_cand` degrades `val_batch` loss.
    adv_val_batch = torch.cat([prompt_ids, torch.tensor([50, 51, 52, 53, 54, 55], dtype=torch.long)]).unsqueeze(0)
    snap_before_rb = extract_stiefel_lora_state_dict(model)
    rb_tuner = VerifierGatedAutoTuner(model, lr=0.25, lr_a=0.1)
    rec_rb = rb_tuner.tune_step(
        [good_cand],
        val_batch=adv_val_batch,
        beta_kl=0.0,
        max_val_regression=0.0,
    )
    assert rec_rb.rolled_back
    assert not rec_rb.updated
    assert rec_rb.val_loss_before is not None and rec_rb.val_loss_after is not None
    assert rec_rb.val_loss_after > rec_rb.val_loss_before

    snap_after_rb = extract_stiefel_lora_state_dict(model)
    for k, v in snap_before_rb.items():
        assert float((snap_after_rb[k] - v).abs().max().item()) == 0.0

    # 4. Strict leakage-guard mode raises ValueError on held-out/test candidates
    strict_tuner = VerifierGatedAutoTuner(
        model, held_out_game_ids=("arc3_secret_09",), strict_leakage_raise=True
    )
    with pytest.raises(ValueError, match="leakage_guard"):
        strict_tuner.score_candidates(
            [CandidateCompletion(prompt_ids, good_comp_ids, good_text, transitions, source_tag="held_out_eval")]
        )


def test_sparse_coadaptation_tuner_reduces_kl_with_surgical_gemma4_attention():
    """
    `SparseCoAdaptationTuner` reduces sparse-vs-dense KL divergence on a synthetic Gemma-4
    model equipped with real `SurgicalGemma4Attention` (`surgical_req_depth=3` vs `0`) while
    keeping all base weights 0.0 frozen and maintaining Stiefel orthonormality.
    """
    model = _SyntheticGemma4CausalLM(vocab_size=48, d_model=32, use_surgical_global=True, seed=404)
    model.eval()
    inject_stiefel_lora(
        model,
        StiefelLoRAConfig(
            rank=8,
            alpha=16.0,
            target_modules=("q_proj", "k_proj", "o_proj"),
            only_global_layers=True,
            skip_k_eq_v_k_proj=True,
        ),
    )
    base_snap = _snapshot_base_weights(model)

    # Sequence long enough (> route_block=4 and > local_window=2) so depth=3 routing is genuinely sparse
    batch = torch.randint(0, 48, (2, 24))

    tuner = SparseCoAdaptationTuner(
        model,
        sparse_req_depth=3,
        lr=3e-2,
        lr_a=3e-2,
        joint_router=False,
        distill_mode="logits",
    )

    kl_before = tuner.evaluate_sparse_vs_dense_kl(batch)
    assert kl_before > 1e-4

    receipts = tuner.co_adapt([batch], num_steps=24)
    assert len(receipts) == 24
    for r in receipts:
        assert r.updated
        assert not r.rolled_back
        assert r.max_stiefel_error <= 1e-5

    kl_after = tuner.evaluate_sparse_vs_dense_kl(batch)
    assert kl_after < kl_before * 0.7
    assert receipts[-1].kl_loss < receipts[0].kl_loss

    # Base weights strictly 0.0 unchanged
    for name, orig in base_snap.items():
        cur = dict(model.named_parameters())[name]
        assert float((cur - orig).abs().max().item()) == 0.0

    # Verify non-regression rollback in SparseCoAdaptationTuner
    snap_before = extract_stiefel_lora_state_dict(model)
    val_batch = torch.randint(0, 48, (2, 24))
    rec_rb = tuner.distill_step(batch, val_input_ids=val_batch, max_val_regression=-1.0)
    assert rec_rb.rolled_back
    assert not rec_rb.updated
    snap_after = extract_stiefel_lora_state_dict(model)
    for k, v in snap_before.items():
        assert float((snap_after[k] - v).abs().max().item()) == 0.0

    # Also test hidden-state distillation mode & joint_router=True initialization/step
    tuner_hidden = SparseCoAdaptationTuner(
        model,
        sparse_req_depth=3,
        lr=1e-2,
        router_lr=1e-2,
        joint_router=True,
        distill_mode="hidden",
    )
    rec_h = tuner_hidden.distill_step(batch)
    assert rec_h.updated
    assert rec_h.joint_router
    assert rec_h.distill_mode == "hidden"
    assert rec_h.max_stiefel_error <= 1e-5


def test_delta_only_safetensors_roundtrip_and_footprint_estimator(tmp_path: Path):
    """Delta-only `.safetensors` save/load round-trip produces exact `0.0` diff + footprint checks."""
    cfg = StiefelLoRAConfig(
        rank=4,
        alpha=8.0,
        target_modules=("q_proj", "k_proj", "o_proj"),
        only_global_layers=True,
        skip_k_eq_v_k_proj=True,
    )
    model_a = _SyntheticGemma4CausalLM(vocab_size=48, d_model=32, use_surgical_global=False, seed=999)
    model_b = _SyntheticGemma4CausalLM(vocab_size=48, d_model=32, use_surgical_global=False, seed=999)

    inject_stiefel_lora(model_a, cfg)
    inject_stiefel_lora(model_b, cfg)

    # Perturb model_a adapters via real optimization step so B != 0 and A moved
    x_ids = torch.randint(0, 48, (2, 10))
    targets = torch.randint(0, 48, (2, 10))
    mgr = StiefelLoRAStepManager(model_a, lr=5e-2, lr_a=5e-2)
    for _ in range(4):
        mgr.zero_grad()
        loss = F.cross_entropy(model_a(x_ids).logits.view(-1, 48), targets.view(-1))
        loss.backward()
        mgr.step()

    # Footprint checks
    fp = estimate_adapter_footprint(model_a, max_adapter_bytes=512 * 1024 * 1024)
    assert fp["num_adapter_modules"] == 2
    assert fp["trainable_params"] == fp["adapter_params"]
    assert 0.0 < fp["trainable_ratio"] < 0.05
    assert fp["within_budget"]

    with pytest.raises(ValueError, match="exceeds max_adapter_bytes"):
        estimate_adapter_footprint(model_a, max_adapter_bytes=16, enforce_limit=True)

    # Save delta-only safetensors
    ckpt_path = tmp_path / "stiefel_lora_delta.safetensors"
    save_info = save_stiefel_lora_adapter(
        model_a, ckpt_path, config=cfg, extra_metadata={"run_id": "wave1_t3"}
    )
    assert save_info["backend"] == "safetensors"
    assert save_info["num_modules"] == 2
    assert save_info["num_tensors"] == 4  # 2 modules * (lora_A, lora_B)
    assert ckpt_path.exists()

    # Verify ONLY lora_A and lora_B tensors are stored (zero base weights!)
    from safetensors.torch import load_file

    raw_saved = load_file(str(ckpt_path), device="cpu")
    assert all(k.endswith(".lora_A") or k.endswith(".lora_B") for k in raw_saved)

    # Load into model_b and verify bit-exact 0.0 forward diff
    load_info = load_stiefel_lora_adapter(model_b, ckpt_path, strict=True)
    assert load_info["loaded_tensors"] == 4
    assert load_info["metadata"]["format"] == "darksnail-stiefel-lora-v1"
    assert load_info["metadata"]["extra.run_id"] == "wave1_t3"

    model_a.eval()
    model_b.eval()
    with torch.no_grad():
        logits_a = model_a(x_ids).logits
        logits_b = model_b(x_ids).logits
    assert float((logits_a - logits_b).abs().max().item()) == 0.0


def test_verifier_gated_autotuner_multibatch_evaluate_loss_and_rollback():
    """
    `VerifierGatedAutoTuner.evaluate_loss` and `tune_step` support multi-batch
    `Sequence[torch.Tensor]` and `Sequence[Mapping]` validation sets with exact mean loss parity
    and multi-batch non-regression rollback while preserving single-tensor/Mapping behavior.
    """
    model = _SyntheticLlamaCausalLM(vocab_size=64, d_model=32, num_layers=2, seed=515)
    inject_stiefel_lora(
        model,
        StiefelLoRAConfig(rank=4, alpha=8.0, target_modules=("q_proj", "o_proj")),
    )
    tuner = VerifierGatedAutoTuner(model, lr=0.2, lr_a=0.1)

    b0 = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.long)
    b1 = torch.tensor([[8, 9, 10, 11, 12, 13, 14, 15, 16]], dtype=torch.long)
    b2 = torch.tensor([[20, 21, 22, 23, 24]], dtype=torch.long)

    # Single-tensor and single-mapping parity
    loss_0 = tuner.evaluate_loss(b0)
    loss_1 = tuner.evaluate_loss(b1)
    loss_2 = tuner.evaluate_loss(b2)
    assert tuner.evaluate_loss({"input_ids": b0}) == pytest.approx(loss_0, rel=1e-6, abs=1e-6)

    # List and tuple of variable-length tensors return exact mean loss
    expected_mean_3 = (loss_0 + loss_1 + loss_2) / 3.0
    assert tuner.evaluate_loss([b0, b1, b2]) == pytest.approx(expected_mean_3, rel=1e-6, abs=1e-6)
    assert tuner.evaluate_loss((b0, b1, b2)) == pytest.approx(expected_mean_3, rel=1e-6, abs=1e-6)

    # 2-tuple of same-shape positive-ID batches is treated as a 2-batch sequence (mean loss)
    b0_alt = torch.tensor([[10, 11, 12, 13, 14, 15, 16]], dtype=torch.long)
    loss_0_alt = tuner.evaluate_loss(b0_alt)
    assert tuner.evaluate_loss((b0, b0_alt)) == pytest.approx(
        0.5 * (loss_0 + loss_0_alt), rel=1e-6, abs=1e-6
    )

    # Sequence of Mapping batches matches exact mean loss
    map_batches = [{"input_ids": b0}, {"input_ids": b1}, {"input_ids": b2}]
    assert tuner.evaluate_loss(map_batches) == pytest.approx(expected_mean_3, rel=1e-6, abs=1e-6)

    # Empty validation sequence raises ValueError
    with pytest.raises(ValueError, match="non-empty"):
        tuner.evaluate_loss([])

    # Multi-batch rollback in tune_step when adversarial multi-batch val set regresses
    transitions = _build_arc3_transitions()
    good_text = "@fluent(color=2, op=conserved) @fluent(color=3, op=delta_pos)"
    prompt_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    good_comp_ids = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.long)
    good_cand = CandidateCompletion(
        prompt_ids=prompt_ids,
        completion_ids=good_comp_ids,
        completion_text=good_text,
        transitions=transitions,
        vision_margin=0.45,
        source_tag="synthetic_train",
    )

    adv_val_batches = [
        torch.cat([prompt_ids, torch.tensor([50, 51, 52, 53, 54, 55], dtype=torch.long)]).unsqueeze(0),
        torch.cat([prompt_ids, torch.tensor([40, 41, 42, 43, 44, 45], dtype=torch.long)]).unsqueeze(0),
    ]
    snap_before = extract_stiefel_lora_state_dict(model)
    rec_rb = tuner.tune_step(
        [good_cand],
        val_batch=adv_val_batches,
        beta_kl=0.0,
        max_val_regression=0.0,
    )
    assert rec_rb.rolled_back is True
    assert rec_rb.updated is False
    assert rec_rb.val_loss_before is not None and rec_rb.val_loss_after is not None
    assert rec_rb.val_loss_after > rec_rb.val_loss_before

    snap_after = extract_stiefel_lora_state_dict(model)
    for k, v in snap_before.items():
        assert float((snap_after[k] - v).abs().max().item()) == 0.0


def _completion_mean_log_prob(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    comp_ids: torch.Tensor,
) -> float:
    with torch.no_grad(), adapters_enabled(model, True):
        full_ids = torch.cat([prompt_ids, comp_ids], dim=0).unsqueeze(0)
        logits = model(full_ids).logits.float()
        lp = int(prompt_ids.numel())
        lc = int(comp_ids.numel())
        pred_logits = logits[:, lp - 1 : lp + lc - 1, :]
        return float(
            (-F.cross_entropy(pred_logits.reshape(-1, pred_logits.shape[-1]), comp_ids)).item()
        )


def test_layer_indices_selective_injection_and_preclip_layer_grad_norms():
    """
    Tests `StiefelLoRAConfig(layer_indices=...)` selective injection (including upper-Global-only
    Gemma-4 filtering) and `StiefelLoRAStepManager.collect_layer_grad_norms()` pre-clip per-layer
    L2 norm & lower-third-vs-upper-two-thirds spike reporting (arXiv:2611.27243v1).
    """
    # 1. Config round-trip serialization with layer_indices
    cfg_rt = StiefelLoRAConfig(
        rank=8,
        alpha=16.0,
        target_modules=("q_proj", "o_proj"),
        only_global_layers=True,
        layer_indices=[23, 29, 35, 41, 47, 53, 59],
    )
    cfg_reloaded = StiefelLoRAConfig.from_dict(cfg_rt.to_dict())
    assert cfg_reloaded.layer_indices == (23, 29, 35, 41, 47, 53, 59)

    # 2. Selective layer_indices injection on a 6-layer homogeneous backbone
    llama6 = _SyntheticLlamaCausalLM(vocab_size=48, d_model=32, num_layers=6, seed=606)
    inject_stiefel_lora(
        llama6,
        StiefelLoRAConfig(
            rank=4,
            alpha=8.0,
            target_modules=("q_proj", "o_proj"),
            only_global_layers=False,
            layer_indices=[2, 4, 5],
        ),
    )
    wrapped_names = [name for name, _ in iter_stiefel_lora_modules(llama6)]
    assert len(wrapped_names) == 6  # 3 layers * (q_proj, o_proj)
    for idx in (0, 1, 3):
        attn = llama6.decoder_layers[idx].self_attn
        assert not isinstance(attn.q_proj, StiefelLoRALinear)
        assert not isinstance(attn.o_proj, StiefelLoRALinear)
    for idx in (2, 4, 5):
        attn = llama6.decoder_layers[idx].self_attn
        assert isinstance(attn.q_proj, StiefelLoRALinear)
        assert isinstance(attn.o_proj, StiefelLoRALinear)

    # 3. Upper-Global-only filtering on a 12-layer heterogeneous Gemma-4-style model (Global at 5 & 11)
    gemma12 = _SyntheticGemma4CausalLM(vocab_size=48, d_model=32, use_surgical_global=False, seed=612)
    extra_layers = []
    for idx in range(6, 12):
        is_global = idx == 11
        attn = _SimpleSelfAttn(32, num_heads=4, is_sliding=not is_global, k_eq_v=is_global)
        extra_layers.append(_SimpleDecoderLayer(32, attn))
    gemma12.language_model.layers.extend(extra_layers)
    inject_stiefel_lora(
        gemma12,
        StiefelLoRAConfig(
            rank=4,
            alpha=8.0,
            target_modules=("q_proj", "k_proj", "o_proj"),
            only_global_layers=True,
            layer_indices=[11],
            skip_k_eq_v_k_proj=True,
        ),
    )
    g12_names = [name for name, _ in iter_stiefel_lora_modules(gemma12)]
    assert len(g12_names) == 2
    assert all("layers.11." in n for n in g12_names)
    assert not isinstance(gemma12.language_model.layers[5].self_attn.q_proj, StiefelLoRALinear)

    # 4. Pre-clip per-layer grad norms & lower-third spike detection BEFORE clip_grad_norm_
    spike_model = _SyntheticLlamaCausalLM(vocab_size=48, d_model=32, num_layers=6, seed=613)
    inject_stiefel_lora(
        spike_model,
        StiefelLoRAConfig(
            rank=4,
            alpha=8.0,
            target_modules=("q_proj",),
            only_global_layers=False,
            layer_indices=[0, 1, 4, 5],
        ),
    )
    mgr = StiefelLoRAStepManager(spike_model, lr=1e-3, lr_a=1e-3, max_grad_norm=1.0)
    mgr.zero_grad()

    # Inject synthetic raw pre-clip gradients: lower-third layers (0, 1) spike at norm 50.0,
    # upper-two-thirds layers (4, 5) sit at norm 2.0 (true ratio = 25.0).
    for idx, target_norm in ((0, 50.0), (1, 50.0), (4, 2.0), (5, 2.0)):
        mod = spike_model.decoder_layers[idx].self_attn.q_proj
        assert isinstance(mod, StiefelLoRALinear)
        mod.lora_A.grad = torch.zeros_like(mod.lora_A)
        g_b = torch.zeros_like(mod.lora_B)
        g_b[0, 0] = target_norm
        mod.lora_B.grad = g_b

    direct_norms = mgr.collect_layer_grad_norms()
    assert direct_norms["layer_0"] == pytest.approx(50.0, rel=1e-5)
    assert direct_norms["layer_1"] == pytest.approx(50.0, rel=1e-5)
    assert direct_norms["layer_4"] == pytest.approx(2.0, rel=1e-5)
    assert direct_norms["layer_5"] == pytest.approx(2.0, rel=1e-5)
    assert direct_norms["lower_third_mean"] == pytest.approx(50.0, rel=1e-5)
    assert direct_norms["upper_two_thirds_mean"] == pytest.approx(2.0, rel=1e-5)
    assert direct_norms["lower_to_upper_ratio"] == pytest.approx(25.0, rel=1e-5)

    # Calling step() with max_grad_norm=1.0 MUST preserve raw pre-clip spike in step_stats
    step_stats = mgr.step()
    lgn = step_stats["layer_grad_norms"]
    assert lgn["layer_0"] == pytest.approx(50.0, rel=1e-5)
    assert lgn["layer_5"] == pytest.approx(2.0, rel=1e-5)
    assert lgn["lower_to_upper_ratio"] == pytest.approx(25.0, rel=1e-5)
    # Meanwhile the actual gradient tensors were clipped to <= max_grad_norm
    clipped_total = float(
        torch.sqrt(sum(p.grad.detach().float().pow(2).sum() for p in mgr.all_trainable_params() if p.grad is not None)).item()
    )
    assert clipped_total <= 1.0 + 1e-4

    # 5. SparseCoAdaptReceipt also populates layer_grad_norms
    gemma_sparse = _SyntheticGemma4CausalLM(vocab_size=48, d_model=32, use_surgical_global=True, seed=614)
    inject_stiefel_lora(
        gemma_sparse,
        StiefelLoRAConfig(
            rank=4,
            alpha=8.0,
            target_modules=("q_proj", "o_proj"),
            only_global_layers=True,
            skip_k_eq_v_k_proj=True,
        ),
    )
    sparse_tuner = SparseCoAdaptationTuner(gemma_sparse, sparse_req_depth=3, lr=1e-2, lr_a=1e-2)
    sparse_rec = sparse_tuner.distill_step(torch.randint(0, 48, (1, 16)))
    assert "layer_5" in sparse_rec.layer_grad_norms
    assert sparse_rec.layer_grad_norms["layer_5"] > 0.0


def test_verifier_gated_autotuner_apex_contrastive_asft_and_zero_leakage():
    """
    Tests APEX contrastive negative push (`apex_neg_weight=0.25`, arXiv:2612.28864v1),
    ASFT stopgrad probability weighting (`use_asft_weighting=True`, arXiv:2611.38977v1),
    strict zero-leakage exclusion of `leakage_blocked` candidates from negative updates,
    and populated `layer_grad_norms` on `AutoTuneStepReceipt`.
    """
    transitions = _build_arc3_transitions()
    good_text = (
        "@fluent(color=2, op=conserved) "
        "@fluent(color=3, op=delta_pos)"
    )
    bad_text = "@fluent(color=3, op=conserved) @fluent(color=2, op=delta_pos)"

    prompt_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    good_comp_ids = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.long)
    bad_comp_ids = torch.tensor([30, 31, 32, 33, 34, 35], dtype=torch.long)
    leaked_comp_ids = torch.tensor([50, 51, 52, 53, 54, 55], dtype=torch.long)

    good_cand = CandidateCompletion(
        prompt_ids=prompt_ids,
        completion_ids=good_comp_ids,
        completion_text=good_text,
        transitions=transitions,
        vision_margin=0.45,
        source_tag="synthetic_train",
    )
    bad_cand = CandidateCompletion(
        prompt_ids=prompt_ids,
        completion_ids=bad_comp_ids,
        completion_text=bad_text,
        transitions=transitions,
        vision_margin=0.45,
        source_tag="synthetic_train",
    )
    leaked_cand = CandidateCompletion(
        prompt_ids=prompt_ids,
        completion_ids=leaked_comp_ids,
        completion_text=bad_text,
        transitions=transitions,
        vision_margin=0.45,
        source_tag="arc3_eval",
        game_id="arc3_secret_09",
    )

    # 1. APEX + ASFT pushes winner log-prob UP and rejected counterexample log-prob DOWN
    model = _SyntheticLlamaCausalLM(vocab_size=64, d_model=32, num_layers=3, seed=707)
    inject_stiefel_lora(
        model,
        StiefelLoRAConfig(
            rank=6,
            alpha=12.0,
            target_modules=("q_proj", "o_proj"),
            only_global_layers=False,
        ),
    )
    tuner = VerifierGatedAutoTuner(
        model,
        lr=3e-2,
        lr_a=2e-2,
        held_out_game_ids=("arc3_secret_09",),
    )

    good_logp_before = _completion_mean_log_prob(model, prompt_ids, good_comp_ids)
    bad_logp_before = _completion_mean_log_prob(model, prompt_ids, bad_comp_ids)

    for _ in range(12):
        rec = tuner.tune_step(
            [good_cand, bad_cand],
            beta_kl=0.01,
            apex_neg_weight=0.25,
            apex_beta=0.5,
            use_asft_weighting=True,
        )
        assert rec.updated is True
        assert rec.rolled_back is False
        assert rec.num_accepted == 1
        assert rec.num_rejected == 1
        assert rec.apex_neg_loss > 0.0
        assert rec.max_stiefel_error <= 1e-5
        assert "layer_0" in rec.layer_grad_norms
        assert "layer_1" in rec.layer_grad_norms
        assert "layer_2" in rec.layer_grad_norms
        assert "lower_third_mean" in rec.layer_grad_norms
        assert "upper_two_thirds_mean" in rec.layer_grad_norms
        assert "lower_to_upper_ratio" in rec.layer_grad_norms
        assert rec.layer_grad_norms["layer_0"] > 0.0

    good_logp_after = _completion_mean_log_prob(model, prompt_ids, good_comp_ids)
    bad_logp_after = _completion_mean_log_prob(model, prompt_ids, bad_comp_ids)
    assert good_logp_after > good_logp_before + 0.1
    assert bad_logp_after < bad_logp_before - 0.05

    # 2. Strict zero-leakage: `leakage_blocked` candidates MUST NEVER enter the APEX negative term
    m_clean = _SyntheticLlamaCausalLM(vocab_size=64, d_model=32, num_layers=3, seed=808)
    m_with_leak = _SyntheticLlamaCausalLM(vocab_size=64, d_model=32, num_layers=3, seed=808)
    cfg = StiefelLoRAConfig(
        rank=4, alpha=8.0, target_modules=("q_proj", "o_proj"), only_global_layers=False, seed=42
    )
    inject_stiefel_lora(m_clean, cfg)
    inject_stiefel_lora(m_with_leak, cfg)

    t_clean = VerifierGatedAutoTuner(m_clean, lr=2e-2, lr_a=1e-2, held_out_game_ids=("arc3_secret_09",))
    t_leak = VerifierGatedAutoTuner(m_with_leak, lr=2e-2, lr_a=1e-2, held_out_game_ids=("arc3_secret_09",))

    r_clean = t_clean.tune_step([good_cand], beta_kl=0.02, apex_neg_weight=0.25, use_asft_weighting=True)
    r_leak = t_leak.tune_step([good_cand, leaked_cand], beta_kl=0.02, apex_neg_weight=0.25, use_asft_weighting=True)

    assert r_clean.apex_neg_loss == 0.0
    assert r_leak.num_leakage_blocked == 1
    assert r_leak.apex_neg_loss == 0.0
    state_clean = extract_stiefel_lora_state_dict(m_clean)
    state_leak = extract_stiefel_lora_state_dict(m_with_leak)
    for k, v in state_clean.items():
        assert float((state_leak[k] - v).abs().max().item()) == 0.0
