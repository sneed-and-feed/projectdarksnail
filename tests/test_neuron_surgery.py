# SPDX-License-Identifier: CC0-1.0
"""Unit tests for `darksnail.neuron_surgery` on mock Gemma 4 (5:1 Local/Global) & Llama models."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from darksnail.gemma4 import (
    Gemma4RMSNorm,
    Gemma4RMSNormNoScale,
    ProportionalRoPESubspaceSplitter,
    apply_gemma4_prope,
    build_gemma4_prope_cache,
)
from darksnail.longbench import WagnerAnswerabilityProbe
from darksnail.neuron_surgery import (
    Gemma4ArchitectureGuard,
    LayerArchitectureInfo,
    NeuronSurgeryLocalizer,
    SurgicalEdit,
    SurgicalInterventionContext,
    SurgicalPatchPlan,
    apply_neuron_surgery,
    build_patch_plan_from_reports,
    load_surgery_patch,
    prope_subspace_indices,
    revert_neuron_surgery,
    save_surgery_patch,
)


# ============================================================================
# Realistic Mock Gemma 4 (Heterogeneous 5:1) & Llama (Homogeneous) Models
# ============================================================================


class MockSwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ffn: int, bias: bool = False):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ffn, bias=bias)
        self.up_proj = nn.Linear(d_model, d_ffn, bias=bias)
        self.down_proj = nn.Linear(d_ffn, d_model, bias=bias)
        self.last_mlp_out: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.silu(self.gate_proj(x)) * self.up_proj(x)
        out = self.down_proj(z)
        self.last_mlp_out = out.detach()
        return out


class MockGemma4Attention(nn.Module):
    """
    Faithful lightweight Gemma 4 attention module supporting:
      - Local sliding-window layers (`is_sliding=True`, explicit `v_proj`, full RoPE),
      - Global full-attention layers (`is_sliding=False`, `attention_k_eq_v=True`,
        `v_proj=None`, `V = v_norm(k_raw)`, `25%` p-RoPE under `hf_split_half` or
        `contiguous_prefix`).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        is_sliding: bool,
        prope_layout: Literal["hf_split_half", "contiguous_prefix"] = "hf_split_half",
        bias: bool = False,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.is_sliding = bool(is_sliding)
        self.layer_type = "sliding_attention" if is_sliding else "full_attention"
        self.attention_k_eq_v = not is_sliding
        self.k_eq_v = not is_sliding
        self.partial_rotary_factor = 1.0 if is_sliding else 0.25
        self.prope_layout = prope_layout

        self.q_proj = nn.Linear(d_model, num_heads * head_dim, bias=bias)
        self.k_proj = nn.Linear(d_model, num_kv_heads * head_dim, bias=bias)
        self.v_proj: Optional[nn.Linear] = (
            nn.Linear(d_model, num_kv_heads * head_dim, bias=bias) if is_sliding else None
        )
        self.o_proj = nn.Linear(num_heads * head_dim, d_model, bias=bias)

        self.q_norm = Gemma4RMSNorm(head_dim)
        self.k_norm = Gemma4RMSNorm(head_dim)
        self.v_norm = Gemma4RMSNormNoScale(head_dim)

        self.splitter = ProportionalRoPESubspaceSplitter(
            head_dim=head_dim,
            p_rope_ratio=self.partial_rotary_factor,
            layout=prope_layout,
        )

        # Telemetry snapshots for bit-exact safety verification
        self.last_q_raw_rope: Optional[torch.Tensor] = None
        self.last_q_raw_nope: Optional[torch.Tensor] = None
        self.last_q_post_rope: Optional[torch.Tensor] = None
        self.last_v_stream: Optional[torch.Tensor] = None
        self.last_o_out: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        q_raw = self.q_proj(x).view(B, S, self.num_heads, self.head_dim)
        k_raw = self.k_proj(x).view(B, S, self.num_kv_heads, self.head_dim)

        q_r, q_n = self.splitter.split(q_raw, layout_override=self.prope_layout)
        self.last_q_raw_rope = q_r.detach().clone()
        self.last_q_raw_nope = q_n.detach().clone()

        q = self.q_norm(q_raw).transpose(1, 2)  # (B, H_q, S, D)
        k = self.k_norm(k_raw).transpose(1, 2)  # (B, H_kv, S, D)
        if self.v_proj is None:
            v = self.v_norm(k_raw).transpose(1, 2)  # Gemma 4 Global: V = v_norm(k_raw)
        else:
            v_raw = self.v_proj(x).view(B, S, self.num_kv_heads, self.head_dim)
            v = self.v_norm(v_raw).transpose(1, 2)

        self.last_v_stream = v.detach().clone()

        cos, sin = build_gemma4_prope_cache(
            S,
            head_dim=self.head_dim,
            theta=10000.0 if self.is_sliding else 1000000.0,
            partial_rotary_factor=self.partial_rotary_factor,
            device=x.device,
            layout=self.prope_layout,
        )
        q = apply_gemma4_prope(q, cos, sin, layout=self.prope_layout)
        k = apply_gemma4_prope(k, cos, sin, layout=self.prope_layout)
        self.last_q_post_rope = q.detach().clone()

        rep = self.num_heads // self.num_kv_heads
        if rep > 1:
            k_full = k.repeat_interleave(rep, dim=1)
            v_full = v.repeat_interleave(rep, dim=1)
        else:
            k_full, v_full = k, v

        scale = 1.0 if not self.is_sliding else (1.0 / (self.head_dim ** 0.5))
        scores = torch.matmul(q, k_full.transpose(-2, -1)) * scale
        probs = F.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v_full).transpose(1, 2).contiguous().view(B, S, -1)
        out = self.o_proj(ctx)
        self.last_o_out = out.detach().clone()
        return out


class MockGemma4DecoderLayer(nn.Module):
    """4-norm Sandwich RMSNorm + `layer_scalar` + Gemma 4 Attention + SwiGLU MLP."""

    def __init__(
        self,
        d_model: int,
        d_ffn: int,
        *,
        is_sliding: bool,
        prope_layout: Literal["hf_split_half", "contiguous_prefix"] = "hf_split_half",
        bias: bool = False,
    ):
        super().__init__()
        self.input_layernorm = Gemma4RMSNorm(d_model)
        self.self_attn = MockGemma4Attention(
            d_model=d_model,
            num_heads=4,
            num_kv_heads=4 if is_sliding else 2,
            head_dim=32 if is_sliding else 64,
            is_sliding=is_sliding,
            prope_layout=prope_layout,
            bias=bias,
        )
        self.post_attention_layernorm = Gemma4RMSNorm(d_model)
        self.pre_feedforward_layernorm = Gemma4RMSNorm(d_model)
        self.mlp = MockSwiGLUMLP(d_model=d_model, d_ffn=d_ffn, bias=bias)
        self.post_feedforward_layernorm = Gemma4RMSNorm(d_model)
        self.layer_scalar = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.post_attention_layernorm(self.self_attn(self.input_layernorm(x)))
        h = h + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(h)))
        return h * self.layer_scalar


class MockGemma4LanguageModel(nn.Module):
    def __init__(
        self,
        num_layers: int = 6,
        d_model: int = 48,
        d_ffn: int = 96,
        prope_layout: Literal["hf_split_half", "contiguous_prefix"] = "hf_split_half",
        bias: bool = False,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                MockGemma4DecoderLayer(
                    d_model=d_model,
                    d_ffn=d_ffn,
                    is_sliding=(i % 6 != 5),
                    prope_layout=prope_layout,
                    bias=bias,
                )
                for i in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        return h


class MockGemma4MultimodalModel(nn.Module):
    """Wraps decoder layers under `model.language_model.layers` matching `google/gemma-4-31B-it`."""

    def __init__(
        self,
        num_layers: int = 6,
        d_model: int = 48,
        d_ffn: int = 96,
        prope_layout: Literal["hf_split_half", "contiguous_prefix"] = "hf_split_half",
        bias: bool = False,
    ):
        super().__init__()
        self.language_model = MockGemma4LanguageModel(
            num_layers=num_layers,
            d_model=d_model,
            d_ffn=d_ffn,
            prope_layout=prope_layout,
            bias=bias,
        )

    def forward(
        self,
        hidden_states: Optional[torch.Tensor] = None,
        *,
        pixel_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert hidden_states is not None
        x = hidden_states if pixel_bias is None else (hidden_states + pixel_bias)
        return self.language_model(x)


class MockLlamaAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int = 4, num_kv_heads: int = 2, head_dim: int = 16):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(d_model, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        rep = self.num_heads // self.num_kv_heads
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        probs = F.softmax(torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5), dim=-1)
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, S, -1)
        return self.o_proj(ctx)


class MockLlamaDecoderLayer(nn.Module):
    """Homogeneous 2-norm Llama 3.1 decoder block (no Sandwich norm, no k_eq_v, no layer_scalar)."""

    def __init__(self, d_model: int = 32, d_ffn: int = 64):
        super().__init__()
        self.input_layernorm = Gemma4RMSNorm(d_model)
        self.self_attn = MockLlamaAttention(d_model=d_model)
        self.post_attention_layernorm = Gemma4RMSNorm(d_model)
        self.mlp = MockSwiGLUMLP(d_model=d_model, d_ffn=d_ffn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.self_attn(self.input_layernorm(x))
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class MockLlamaModel(nn.Module):
    """Wraps decoder layers under `model.model.layers` matching `Meta-Llama-3.1-8B-Instruct`."""

    def __init__(self, num_layers: int = 4, d_model: int = 32, d_ffn: int = 64):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [MockLlamaDecoderLayer(d_model=d_model, d_ffn=d_ffn) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.model.layers:
            h = layer(h)
        return h


class MockParams4bit(nn.Parameter):
    """Mimics `bitsandbytes.nn.Params4bit` packed uint8 weight tensor."""

    def __new__(cls, data: torch.Tensor):
        return nn.Parameter.__new__(cls, data, requires_grad=False)


class MockLinear4bit(nn.Module):
    """Mimics `bitsandbytes.nn.Linear4bit` with packed uint8 `(N/2, 1)` weight & `quant_state`."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        packed_n = (in_features * out_features) // 2
        self.weight = MockParams4bit(torch.randint(0, 255, (packed_n, 1), dtype=torch.uint8))
        self.quant_state = {"blocksize": 64, "quant_type": "nf4"}


# ============================================================================
# 1. Architecture Guard & Introspection Tests
# ============================================================================


def test_inspect_decoder_layer_gemma4_and_llama():
    torch.manual_seed(0)
    gemma = MockGemma4MultimodalModel(num_layers=6, d_model=48, d_ffn=96, prope_layout="hf_split_half")
    infos = Gemma4ArchitectureGuard.inspect_model(gemma)
    assert len(infos) == 6

    # Local sliding layers 0..4
    for i in range(5):
        info: LayerArchitectureInfo = infos[i]
        assert info.is_heterogeneous is True
        assert info.is_global_layer is False
        assert info.attention_k_eq_v is False
        assert info.has_sandwich_norm is True
        assert info.has_layer_scalar is True
        assert info.has_qk_norm is True
        assert info.is_quantized_4bit is False
        assert info.head_dim == 32
        assert info.num_heads == 4
        assert info.num_kv_heads == 4
        assert info.d_rope == 32
        assert info.d_nope == 0

    # Global full-attention layer 5
    g_info = infos[5]
    assert g_info.is_heterogeneous is True
    assert g_info.is_global_layer is True
    assert g_info.attention_k_eq_v is True
    assert g_info.has_sandwich_norm is True
    assert g_info.has_layer_scalar is True
    assert g_info.has_qk_norm is True
    assert g_info.is_quantized_4bit is False
    assert g_info.head_dim == 64
    assert g_info.num_heads == 4
    assert g_info.num_kv_heads == 2
    assert g_info.d_rope == 16
    assert g_info.d_nope == 48
    assert g_info.prope_layout == "hf_split_half"

    # Homogeneous Llama model
    llama = MockLlamaModel(num_layers=4, d_model=32, d_ffn=64)
    l_infos = Gemma4ArchitectureGuard.inspect_model(llama)
    assert len(l_infos) == 4
    for info in l_infos:
        assert info.is_heterogeneous is False
        assert info.is_global_layer is True
        assert info.attention_k_eq_v is False
        assert info.has_sandwich_norm is False
        assert info.has_layer_scalar is False
        assert info.has_qk_norm is False
        assert info.is_quantized_4bit is False
        assert info.head_dim == 16
        assert info.num_heads == 4
        assert info.num_kv_heads == 2


def test_architecture_guard_blocks_4bit_and_unsafe_k_eq_v():
    torch.manual_seed(1)
    gemma = MockGemma4MultimodalModel(num_layers=6, d_model=48, d_ffn=96)
    global_layer = gemma.language_model.layers[5]

    # 1. Unsafe k_proj mutation on attention_k_eq_v=True must raise unless explicitly opted in
    with pytest.raises(ValueError, match="attention_k_eq_v"):
        Gemma4ArchitectureGuard.assert_editable_linear(
            global_layer.self_attn.k_proj,
            "layers.5.self_attn.k_proj",
            is_k_eq_v_k_proj=True,
        )
    # Explicit opt-in succeeds
    Gemma4ArchitectureGuard.assert_editable_linear(
        global_layer.self_attn.k_proj,
        "layers.5.self_attn.k_proj",
        is_k_eq_v_k_proj=True,
        allow_k_eq_v_mutation=True,
    )

    # 2. Quantized 4-bit projection detection & hard block recommending bfloat16 fallback
    global_layer.mlp.down_proj = MockLinear4bit(in_features=96, out_features=48)
    info = Gemma4ArchitectureGuard.inspect_decoder_layer(global_layer, 5, total_layers=6)
    assert info.is_quantized_4bit is True
    assert "mlp.down_proj" in info.quantized_projections
    assert info.intermediate_size == 96
    assert info.hidden_size == 48

    with pytest.raises(ValueError, match="bfloat16"):
        Gemma4ArchitectureGuard.assert_editable_linear(
            global_layer.mlp.down_proj, "layers.5.mlp.down_proj"
        )

    # Applying a plan targeting the quantized down_proj must fail cleanly before any weight mutation
    plan = SurgicalPatchPlan(
        edits=[
            SurgicalEdit(layer_idx=5, kind="mlp_column_dampen", indices=[0, 1], scale=0.0),
        ]
    )
    with pytest.raises(ValueError, match="bfloat16"):
        apply_neuron_surgery(gemma, plan)


# ============================================================================
# 2. Contrastive MLP Neuron Localization (100% Top-k Recall)
# ============================================================================


@pytest.mark.parametrize("method", ["mean_diff", "cohen_d", "abs_ratio"])
def test_localize_mlp_neurons_100pct_recall_on_planted_hallucination_neurons(method):
    torch.manual_seed(42)
    d_model, d_ffn = 48, 96
    model = MockGemma4MultimodalModel(num_layers=6, d_model=d_model, d_ffn=d_ffn)
    model.eval()

    # Isolate layer 0 so input channel 0 directly drives planted hallucination neurons cleanly
    planted = [3, 17, 42, 71, 88]
    layer0 = model.language_model.layers[0]
    with torch.no_grad():
        layer0.mlp.gate_proj.weight.zero_()
        layer0.mlp.up_proj.weight.zero_()
        # Small shared baseline for non-planted neurons
        layer0.mlp.gate_proj.weight[:, 1:] = torch.randn(d_ffn, d_model - 1) * 0.05
        layer0.mlp.up_proj.weight[:, 1:] = torch.randn(d_ffn, d_model - 1) * 0.05
        # Plant strong selectivity to feature dim 0 for the planted hallucination neurons
        for idx in planted:
            layer0.mlp.gate_proj.weight[idx, 0] = 6.0
            layer0.mlp.up_proj.weight[idx, 0] = 6.0
        # Keep attention tiny so feature dim 0 survives cleanly into MLP
        layer0.self_attn.o_proj.weight.mul_(0.01)

    # Vision-ablation style dict batches: positive = blueprint-conditioned vs negative = blank-image
    base_h = torch.randn(4, 8, d_model) * 0.1
    base_h[..., 0] = 0.0

    pos_bias = torch.zeros_like(base_h)
    pos_bias[..., 0] = 3.0  # activates planted neurons strongly
    neg_bias = torch.zeros_like(base_h)  # blank image -> dim 0 stays 0

    pos_batch = {"hidden_states": base_h, "pixel_bias": pos_bias}
    neg_batch = {"hidden_states": base_h, "pixel_bias": neg_bias}

    reports = NeuronSurgeryLocalizer.localize_mlp_neurons(
        model,
        positive_inputs=[pos_batch],
        negative_inputs=[neg_batch],
        layer_indices=[0, 5],
        top_k=len(planted),
        method=method,
    )
    assert set(reports.keys()) == {0, 5}
    rep0 = reports[0]
    assert rep0.d_ffn == d_ffn
    assert rep0.num_positive_tokens == 32
    assert rep0.num_negative_tokens == 32
    assert set(rep0.top_indices) == set(planted), (
        f"Method {method}: expected planted {planted}, got {rep0.top_indices}"
    )


def test_localize_mlp_neurons_last_token_answerability_mode():
    torch.manual_seed(7)
    d_model, d_ffn = 32, 64
    model = MockLlamaModel(num_layers=4, d_model=d_model, d_ffn=d_ffn)
    model.eval()

    planted = [5, 21, 50]
    layer0 = model.model.layers[0]
    with torch.no_grad():
        layer0.self_attn.o_proj.weight.zero_()
        layer0.mlp.gate_proj.weight.zero_()
        layer0.mlp.up_proj.weight.zero_()
        for idx in planted:
            layer0.mlp.gate_proj.weight[idx, 0] = 5.0
            layer0.mlp.up_proj.weight[idx, 0] = 5.0

    # Contrastive signal exists ONLY at the last prompt token position (-1)
    x_ans = torch.randn(6, 10, d_model) * 0.05
    x_unans = x_ans.clone()
    x_ans[:, -1, 0] = 2.5
    x_unans[:, -1, 0] = -2.5

    reports = NeuronSurgeryLocalizer.localize_mlp_neurons(
        model,
        positive_inputs=x_ans,
        negative_inputs=x_unans,
        layer_indices=[0],
        top_k=len(planted),
        method="mean_diff",
        token_positions="last",
    )
    rep = reports[0]
    assert rep.num_positive_tokens == 6
    assert rep.num_negative_tokens == 6
    assert set(rep.top_indices) == set(planted)


# ============================================================================
# 3. Contrastive p-RoPE Channel Localization (Zero Leakage into q_rope)
# ============================================================================


@pytest.mark.parametrize("layout", ["hf_split_half", "contiguous_prefix"])
def test_localize_prope_channels_isolates_q_nope_zero_rope_leakage(layout):
    torch.manual_seed(123)
    d_model, d_ffn = 48, 96
    model = MockGemma4MultimodalModel(
        num_layers=6, d_model=d_model, d_ffn=d_ffn, prope_layout=layout
    )
    model.eval()

    # Keep layers 0..4 as identity pass-through so we can plant exact contrastive signal at Global layer 5
    with torch.no_grad():
        for i in range(5):
            lyr = model.language_model.layers[i]
            lyr.self_attn.o_proj.weight.zero_()
            lyr.mlp.down_proj.weight.zero_()

        g_layer = model.language_model.layers[5]
        attn = g_layer.self_attn
        rope_local, nope_local = prope_subspace_indices(
            attn.head_dim, p_rope_ratio=0.25, layout=layout
        )
        rope_row_set = {
            h * attn.head_dim + r for h in range(attn.num_heads) for r in rope_local
        }

        # Zero out dim-0 coupling everywhere in q_proj and k_proj, then plant ONLY on specific q_nope rows
        attn.q_proj.weight[:, 0] = 0.0
        attn.k_proj.weight[:, 0] = 0.0
        planted_hc: List[Tuple[int, int]] = [(0, 2), (1, 15), (2, 31), (3, 47)]
        planted_rows = [h * attn.head_dim + nope_local[c] for h, c in planted_hc]
        for row in planted_rows:
            attn.q_proj.weight[row, 0] = 5.0

    # Positive vs negative inputs differ ONLY along feature dim 0, keeping input_layernorm RMS matched
    # by placing equal-energy anti-correlated dummy signal on an unused channel (dim 1) with zero weight
    with torch.no_grad():
        g_layer.self_attn.q_proj.weight[:, 1] = 0.0
        g_layer.self_attn.k_proj.weight[:, 1] = 0.0

    x_base = torch.randn(4, 6, d_model) * 0.2
    x_base[..., 0] = 0.0
    x_base[..., 1] = 0.0

    x_pos = x_base.clone()
    x_pos[..., 0] = 2.0
    x_pos[..., 1] = 0.0

    x_neg = x_base.clone()
    x_neg[..., 0] = 0.0
    x_neg[..., 1] = 2.0  # Identical per-token RMS -> identical input_layernorm scale!

    # Default layer_indices=None on heterogeneous Gemma 4 must automatically select Global layer 5
    reports = NeuronSurgeryLocalizer.localize_prope_channels(
        model,
        positive_inputs=x_pos,
        negative_inputs=x_neg,
        p_rope_ratio=0.25,
        prope_layout=layout,
        top_k=len(planted_hc),
    )
    assert list(reports.keys()) == [5]
    rep = reports[5]
    assert rep.d_rope == 16
    assert rep.d_nope == 48
    assert rep.attention_k_eq_v is True
    assert rep.q_rope_energy <= 1e-10
    assert rep.q_nope_energy > 10.0
    assert rep.q_nope_energy_fraction == pytest.approx(1.0, abs=1e-6)
    assert rep.nope_energy_fraction == pytest.approx(1.0, abs=1e-6)
    assert set(rep.top_q_nope_head_channels) == set(planted_hc)
    assert set(rep.top_q_nope_row_indices) == set(planted_rows)
    # Zero cross-talk into q_rope rows
    assert set(rep.top_q_nope_row_indices).isdisjoint(rope_row_set)


# ============================================================================
# 4. Reversible Surgery, Sandwich RMSNorm Safety, & Context Manager
# ============================================================================


def test_apply_revert_and_context_manager_exact_bitwise_parity():
    torch.manual_seed(99)
    model = MockGemma4MultimodalModel(num_layers=6, d_model=48, d_ffn=96, prope_layout="hf_split_half")
    model.eval()
    x = torch.randn(2, 6, 48)

    with torch.no_grad():
        orig_out = model(x).clone()
        orig_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    _, nope_local = prope_subspace_indices(64, p_rope_ratio=0.25, layout="hf_split_half")
    nope_rows = [0 * 64 + nope_local[0], 1 * 64 + nope_local[10], 3 * 64 + nope_local[40]]
    direction = torch.randn(48)

    plan = SurgicalPatchPlan(
        edits=[
            SurgicalEdit(layer_idx=5, kind="mlp_column_dampen", indices=[1, 5, 19], scale=0.0),
            SurgicalEdit(
                layer_idx=5,
                kind="q_nope_subspace_steer",
                indices=nope_rows,
                scale=0.25,
                p_rope_ratio=0.25,
                prope_layout="hf_split_half",
                index_space="q_proj_row",
            ),
            SurgicalEdit(
                layer_idx=5,
                kind="residual_subspace_project",
                target="self_attn.o_proj",
                direction=direction,
                scale=0.0,
            ),
        ]
    )

    # 1. Explicit apply + revert
    handle = apply_neuron_surgery(model, plan)
    assert handle.applied is True
    assert handle.reverted is False
    assert handle.backup_bytes > 0

    with torch.no_grad():
        patched_out = model(x).clone()
    assert (patched_out - orig_out).abs().max().item() > 1e-4

    revert_neuron_surgery(model, handle)
    assert handle.reverted is True
    # Idempotent second revert call
    revert_neuron_surgery(model, handle)

    with torch.no_grad():
        restored_out = model(x).clone()
    assert (restored_out - orig_out).abs().max().item() == 0.0
    for k, v in model.state_dict().items():
        assert (v - orig_state[k]).abs().max().item() == 0.0

    # 2. SurgicalInterventionContext guarantees bit-exact revert even on exception
    with pytest.raises(RuntimeError, match="forced failure"):
        with SurgicalInterventionContext(model, plan) as ctx_handle:
            assert ctx_handle.applied is True
            with torch.no_grad():
                inside_out = model(x)
            assert (inside_out - patched_out).abs().max().item() == 0.0
            raise RuntimeError("forced failure")

    with torch.no_grad():
        after_exc_out = model(x)
    assert (after_exc_out - orig_out).abs().max().item() == 0.0
    for k, v in model.state_dict().items():
        assert (v - orig_state[k]).abs().max().item() == 0.0


def test_mlp_column_dampen_alters_direction_despite_sandwich_rmsnorm():
    torch.manual_seed(11)
    model = MockGemma4MultimodalModel(num_layers=6, d_model=48, d_ffn=96)
    model.eval()
    layer = model.language_model.layers[5]
    x = torch.randn(2, 5, 48)

    with torch.no_grad():
        y_orig = layer(x).clone()
        # Check backup footprint for dampening 8 columns is strictly 48 * 8 * 4 bytes = 1536 bytes
        plan = SurgicalPatchPlan(
            edits=[
                SurgicalEdit(
                    layer_idx=5,
                    kind="mlp_column_dampen",
                    indices=[0, 3, 7, 12, 20, 35, 60, 81],
                    scale=0.0,
                )
            ]
        )

    with SurgicalInterventionContext(model, plan) as handle:
        assert handle.backup_bytes == 48 * 8 * 4
        with torch.no_grad():
            y_patched = layer(x).clone()
            # Directional change survives post_feedforward_layernorm (cosine < 1.0)
            cos_sim = F.cosine_similarity(y_orig.reshape(-1, 48), y_patched.reshape(-1, 48), dim=-1)
            assert float(cos_sim.mean().item()) < 0.9999
            assert (y_orig - y_patched).abs().max().item() > 1e-3


# ============================================================================
# 5. q_nope_subspace_steer: attention_k_eq_v & Q_rope Bit-Exact Safety Proof
# ============================================================================


@pytest.mark.parametrize("layout", ["hf_split_half", "contiguous_prefix"])
@pytest.mark.parametrize("mode", ["channel_scale", "subspace_project"])
def test_q_nope_subspace_steer_preserves_q_rope_and_v_stream_bit_exact(layout, mode):
    torch.manual_seed(2026)
    model = MockGemma4MultimodalModel(
        num_layers=6, d_model=48, d_ffn=96, prope_layout=layout, bias=True
    )
    model.eval()
    g_layer = model.language_model.layers[5]
    attn = g_layer.self_attn
    x = torch.randn(2, 6, 48)

    with torch.no_grad():
        _ = g_layer(x)
        orig_q_rope = attn.last_q_raw_rope.clone()
        orig_q_nope = attn.last_q_raw_nope.clone()
        orig_v_stream = attn.last_v_stream.clone()
        orig_k_weight = attn.k_proj.weight.detach().clone()

    rope_local, nope_local = prope_subspace_indices(
        attn.head_dim, p_rope_ratio=0.25, layout=layout
    )

    if mode == "channel_scale":
        target_rows = [h * attn.head_dim + nope_local[c] for h in range(attn.num_heads) for c in (0, 5, 23)]
        edit = SurgicalEdit(
            layer_idx=5,
            kind="q_nope_subspace_steer",
            indices=target_rows,
            scale=0.1,
            p_rope_ratio=0.25,
            prope_layout=layout,
            index_space="q_proj_row",
        )
    else:
        # Rank-2 orthogonal projector strictly inside per-head 48-D q_nope subspace
        u_dir = torch.randn(2, len(nope_local))
        edit = SurgicalEdit(
            layer_idx=5,
            kind="q_nope_subspace_steer",
            direction=u_dir,
            scale=0.0,
            p_rope_ratio=0.25,
            prope_layout=layout,
        )

    plan = SurgicalPatchPlan(edits=[edit])
    with SurgicalInterventionContext(model, plan):
        with torch.no_grad():
            _ = g_layer(x)
            new_q_rope = attn.last_q_raw_rope.clone()
            new_q_nope = attn.last_q_raw_nope.clone()
            new_v_stream = attn.last_v_stream.clone()

            # 1. Q_nope MUST be meaningfully altered
            assert (new_q_nope - orig_q_nope).abs().max().item() > 1e-3
            # 2. Q_rope MUST be 0.0 bit-identical
            assert (new_q_rope - orig_q_rope).abs().max().item() == 0.0
            # 3. V = v_norm(k_raw) stream MUST be 0.0 bit-identical (attention_k_eq_v safety proof!)
            assert (new_v_stream - orig_v_stream).abs().max().item() == 0.0
            # 4. k_proj weights MUST be 0.0 bit-identical
            assert (attn.k_proj.weight - orig_k_weight).abs().max().item() == 0.0

    # Guard rejects attempting to steer a q_rope row!
    bad_rope_row = 0 * attn.head_dim + rope_local[0]
    bad_plan = SurgicalPatchPlan(
        edits=[
            SurgicalEdit(
                layer_idx=5,
                kind="q_nope_subspace_steer",
                indices=[bad_rope_row],
                scale=0.0,
                p_rope_ratio=0.25,
                prope_layout=layout,
                index_space="q_proj_row",
            )
        ]
    )
    with pytest.raises(ValueError, match="q_rope"):
        apply_neuron_surgery(model, bad_plan)


# ============================================================================
# 6. residual_subspace_project: Probe Cancellation & Orthogonal Preservation
# ============================================================================


@pytest.mark.parametrize("target", ["self_attn.o_proj", "mlp.down_proj"])
def test_residual_subspace_project_cancels_target_preserves_orthogonal_complement(target):
    torch.manual_seed(55)
    d_model = 48
    model = MockGemma4MultimodalModel(num_layers=6, d_model=d_model, d_ffn=96, bias=True)
    model.eval()
    g_layer = model.language_model.layers[5]
    x = torch.randn(3, 7, d_model)

    # Rank-2 target subspace in R^{d_model}
    raw_dirs = torch.randn(2, d_model)
    u_orth, _ = torch.linalg.qr(raw_dirs.t().double(), mode="reduced")  # (d_model, 2)
    u_orth_f = u_orth.float()

    with torch.no_grad():
        _ = g_layer(x)
        orig_out = (
            g_layer.self_attn.last_o_out.clone()
            if target == "self_attn.o_proj"
            else g_layer.mlp.last_mlp_out.clone()
        )
        # Ensure original output actually has non-trivial energy along U
        assert torch.matmul(orig_out, u_orth_f).abs().max().item() > 1e-2

    plan = SurgicalPatchPlan(
        edits=[
            SurgicalEdit(
                layer_idx=5,
                kind="residual_subspace_project",
                target=target,
                direction=raw_dirs,
                scale=0.0,
            )
        ]
    )

    with SurgicalInterventionContext(model, plan):
        with torch.no_grad():
            if target == "self_attn.o_proj":
                # Run directly on the same input to o_proj via g_layer(x)
                _ = g_layer(x)
                new_out = g_layer.self_attn.last_o_out.clone()
            else:
                # Feed exact same pre-MLP tensor so only down_proj changed
                h_mid = x + g_layer.post_attention_layernorm(
                    g_layer.self_attn(g_layer.input_layernorm(x))
                )
                new_out = g_layer.mlp(g_layer.pre_feedforward_layernorm(h_mid))

            # 1. Target subspace component is cancelled to <= 1e-5
            proj_along_u = torch.matmul(new_out, u_orth_f)
            assert proj_along_u.abs().max().item() <= 1e-5

            # 2. Orthogonal complement (I - U U^T) y is preserved to <= 1e-5
            orig_perp = orig_out - torch.matmul(torch.matmul(orig_out, u_orth_f), u_orth_f.t())
            new_perp = new_out - torch.matmul(torch.matmul(new_out, u_orth_f), u_orth_f.t())
            assert (new_perp - orig_perp).abs().max().item() <= 1e-5


# ============================================================================
# 7. Delta-Only .safetensors Round-Trip & build_patch_plan_from_reports
# ============================================================================


def test_safetensors_delta_roundtrip_and_build_patch_plan_from_reports(tmp_path: Path):
    torch.manual_seed(314)
    d_model, d_ffn = 48, 96
    model = MockGemma4MultimodalModel(num_layers=6, d_model=d_model, d_ffn=d_ffn, prope_layout="hf_split_half")
    model.eval()

    x_pos = torch.randn(3, 5, d_model) + 0.5
    x_neg = torch.randn(3, 5, d_model) - 0.5
    x_eval = torch.randn(2, 6, d_model)

    # 1. Localize MLP neurons and p-RoPE channels
    mlp_reports = NeuronSurgeryLocalizer.localize_mlp_neurons(
        model, x_pos, x_neg, layer_indices=[5], top_k=8, method="cohen_d"
    )
    prope_reports = NeuronSurgeryLocalizer.localize_prope_channels(
        model, x_pos, x_neg, layer_indices=[5], p_rope_ratio=0.25, prope_layout="hf_split_half", top_k=8
    )

    # 2. Fit a real WagnerAnswerabilityProbe on synthetic Layer-5 hidden states
    probe = WagnerAnswerabilityProbe(hidden_dim=d_model, l2_reg=1.0)
    h_train = torch.cat([torch.randn(20, d_model) + 1.0, torch.randn(20, d_model) - 1.0], dim=0)
    y_train = torch.cat([torch.ones(20), torch.zeros(20)], dim=0)
    probe.fit(h_train, y_train, steps=60)

    # 3. Build validated SurgicalPatchPlan directly from reports + WagnerAnswerabilityProbe
    plan = build_patch_plan_from_reports(
        mlp_reports=mlp_reports,
        prope_reports=prope_reports,
        probe_direction=probe,
        probe_layer_idx=5,
        mlp_top_k=6,
        mlp_scale=0.2,
        prope_top_k=6,
        prope_scale=0.5,
        probe_target="self_attn.o_proj",
        probe_scale=0.0,
        name="gemma4_hallucination_and_answerability_patch",
        model_id="google/gemma-4-31B-it",
        metadata={"track": "wave1-track2"},
        model=model,
    )
    assert len(plan.edits) == 3
    summary = plan.summary()
    assert summary["num_edits"] == 3
    assert summary["layers"] == [5]

    # 4. Run forward pass with original in-memory plan
    with SurgicalInterventionContext(model, plan):
        with torch.no_grad():
            out_orig_plan = model(x_eval).clone()

    # 5. Save delta-only patch to .safetensors and verify tiny file size (< 1 MB)
    patch_file = tmp_path / "gemma4_delta_patch.safetensors"
    save_info = save_surgery_patch(plan, patch_file)
    assert patch_file.is_file()
    assert save_info["file_size_bytes"] < 1024 * 1024  # strictly < 1 MB (actually a few KB!)
    assert save_info["file_size_bytes"] < 64 * 1024

    # 6. Load back and verify identical patched forward outputs (0.0 diff)
    loaded_plan = load_surgery_patch(patch_file)
    assert loaded_plan.name == plan.name
    assert loaded_plan.model_id == plan.model_id
    assert loaded_plan.metadata == {"track": "wave1-track2"}
    assert len(loaded_plan.edits) == len(plan.edits)

    with SurgicalInterventionContext(model, loaded_plan):
        with torch.no_grad():
            out_loaded_plan = model(x_eval).clone()

    assert (out_orig_plan - out_loaded_plan).abs().max().item() == 0.0
