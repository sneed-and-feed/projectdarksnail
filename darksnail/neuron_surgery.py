# SPDX-License-Identifier: CC0-1.0
"""
darksnail.neuron_surgery: Gemma-4-Aware Contrastive Neuron & p-RoPE Circuit Surgery
for Project DarkSnail (`google/gemma-4-31B-it` & `Meta-Llama-3.1-8B-Instruct`).

Provides four cohesive, zero-full-checkpoint-copy surgical capabilities:
1. `Gemma4ArchitectureGuard` & `LayerArchitectureInfo`:
   Inspects heterogeneous Gemma 4 (5:1 Local/Global, `attention_k_eq_v=True`, 4-norm
   Sandwich RMSNorm, `layer_scalar`, QK-Norm, `25%` `p-RoPE`) and homogeneous Llama
   decoder layers, enforcing hard safety guards against in-place mutation of 4-bit
   quantized (`bitsandbytes` `Params4bit`/`Linear4bit`/non-float) weights and unsafe
   `k_proj` edits on `attention_k_eq_v=True` layers (where `V = v_norm(k_raw)`).
2. `NeuronSurgeryLocalizer`:
   - `localize_mlp_neurons`: Hooks `mlp.down_proj` pre-forward inputs
     `z_mlp = act(gate_proj(x)) * up_proj(x)` to compute exact float64-accumulated
     contrastive neuron scores (`mean_diff`, `cohen_d`, `abs_ratio`) for
     vision-ablation hallucination localization and Layer-29 answerability/abstention
     localization.
   - `localize_prope_channels`: Uses `ProportionalRoPESubspaceSplitter` from
     `darksnail.gemma4` to attribute contrastive query/key signal strictly inside the
     75% semantic `q_nope` / `k_nope` subspace vs. 25% `q_rope` / `k_rope` subspace
     under both `hf_split_half` and `contiguous_prefix` layouts.
3. Reversible, Norm-Safe Surgical Patching (`SurgicalEdit`, `SurgicalPatchPlan`,
   `SurgicalInterventionHandle`, `SurgicalInterventionContext`, `apply_neuron_surgery`,
   `revert_neuron_surgery`):
   - `"mlp_column_dampen"`: Directional column dampening on `mlp.down_proj.weight`
     before `post_feedforward_layernorm` (immune to Sandwich RMSNorm rescaling).
   - `"q_nope_subspace_steer"`: Channel scaling or rank-k orthogonal projection
     strictly inside the `q_nope` rows of `self_attn.q_proj` on Global layers
     (`q_rope` and `k_proj`/`V` remain 0.0 bit-identical).
   - `"residual_subspace_project"`: Rank-k orthogonal projection
     `W <- (I - (1 - alpha) U U^T) W` on `self_attn.o_proj` or `mlp.down_proj`
     output space (e.g. `WagnerAnswerabilityProbe` or hallucination direction),
     preserving orthogonal complement norms.
4. Delta-Only Serialization (`save_surgery_patch` / `load_surgery_patch`) &
   `build_patch_plan_from_reports`:
   Serializes only sparse indices, scales, and compact direction tensors to a single
   `.safetensors` file with embedded JSON metadata (< 5 MB, Cloud Run tmpfs-safe).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from .gemma4 import (
    GLOBAL_LAYER_INDICES,
    Gemma4_31B_Spec,
    ProportionalRoPESubspaceSplitter,
)
from .hooks import discover_decoder_layers


# ============================================================================
# 1. p-RoPE Subspace Indexing Helpers
# ============================================================================


PRoPELayout = Literal["hf_split_half", "contiguous_prefix"]
AttributionMethod = Literal["mean_diff", "cohen_d", "abs_ratio"]
SelectionMode = Literal["abs", "positive", "negative"]
SurgicalEditKind = Literal[
    "mlp_column_dampen",
    "q_nope_subspace_steer",
    "residual_subspace_project",
]
IndexSpace = Literal["q_proj_row", "nope_flat", "nope_channel"]


def prope_subspace_indices(
    head_dim: int,
    p_rope_ratio: float = 0.25,
    layout: PRoPELayout = "hf_split_half",
) -> Tuple[List[int], List[int]]:
    """
    Returns `(rope_local_indices, nope_local_indices)` within `[0, head_dim)` matching
    `ProportionalRoPESubspaceSplitter.split(x)` bit-for-bit under both
    `"hf_split_half"` and `"contiguous_prefix"` layouts.
    """
    splitter = ProportionalRoPESubspaceSplitter(
        head_dim=int(head_dim),
        p_rope_ratio=float(p_rope_ratio),
        layout=layout,
    )
    if layout == "contiguous_prefix":
        rope_idx = list(range(0, splitter.d_rope))
        nope_idx = list(range(splitter.d_rope, splitter.head_dim))
        return rope_idx, nope_idx
    elif layout == "hf_split_half":
        half = splitter.head_dim // 2
        ra = splitter.rope_angles
        rope_idx = list(range(0, ra)) + list(range(half, half + ra))
        nope_idx = list(range(ra, half)) + list(range(half + ra, splitter.head_dim))
        return rope_idx, nope_idx
    else:
        raise ValueError(f"Unsupported p-RoPE layout: {layout!r}")


def prope_flat_row_indices(
    num_heads: int,
    head_dim: int,
    p_rope_ratio: float = 0.25,
    layout: PRoPELayout = "hf_split_half",
    head_indices: Optional[Sequence[int]] = None,
    nope_channel_indices: Optional[Sequence[int]] = None,
) -> List[int]:
    """
    Maps head indices and local `nope` channel slots `[0, d_nope)` to exact row indices
    in a `(num_heads * head_dim, d_model)` `q_proj` weight matrix.
    """
    _, nope_local = prope_subspace_indices(head_dim, p_rope_ratio=p_rope_ratio, layout=layout)
    d_nope = len(nope_local)
    heads = list(range(int(num_heads))) if head_indices is None else [int(h) for h in head_indices]
    for h in heads:
        if h < 0 or h >= int(num_heads):
            raise ValueError(f"head index {h} out of range [0, {num_heads}).")

    if nope_channel_indices is None:
        channels = list(range(d_nope))
    else:
        channels = [int(c) for c in nope_channel_indices]
        for c in channels:
            if c < 0 or c >= d_nope:
                raise ValueError(f"nope channel index {c} out of range [0, {d_nope}).")

    rows: List[int] = []
    for h in heads:
        base = h * int(head_dim)
        for c in channels:
            rows.append(base + nope_local[c])
    return rows


# ============================================================================
# 2. Gemma 4 Architecture Guard & Layer Introspection
# ============================================================================


@dataclass(frozen=True)
class LayerArchitectureInfo:
    """Architectural summary of a single decoder layer for safe neuron/circuit surgery."""

    layer_idx: int
    total_layers: Optional[int] = None
    is_global_layer: bool = True
    is_heterogeneous: bool = False
    attention_k_eq_v: bool = False
    has_sandwich_norm: bool = False
    has_layer_scalar: bool = False
    has_qk_norm: bool = False
    is_quantized_4bit: bool = False
    quantized_projections: Tuple[str, ...] = ()
    head_dim: int = 0
    num_heads: int = 0
    num_kv_heads: int = 0
    d_rope: int = 0
    d_nope: int = 0
    partial_rotary_factor: float = 1.0
    prope_layout: PRoPELayout = "hf_split_half"
    hidden_size: int = 0
    intermediate_size: int = 0


def _infer_linear_dims(linear: Optional[nn.Module]) -> Tuple[int, int]:
    """Safely extracts `(in_features, out_features)` even on 4-bit packed `bitsandbytes` layers."""
    if linear is None:
        return 0, 0
    in_f = getattr(linear, "in_features", None)
    out_f = getattr(linear, "out_features", None)
    if in_f is not None and out_f is not None:
        return int(in_f), int(out_f)
    weight = getattr(linear, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.dim() == 2:
        return int(weight.shape[1]), int(weight.shape[0])
    return 0, 0


class Gemma4ArchitectureGuard:
    """
    Introspects Gemma 4 / Llama decoder layers and enforces hard safety invariants
    before any in-place weight mutation occurs.
    """

    _ATTN_PROJECTIONS: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    _MLP_PROJECTIONS: Tuple[str, ...] = ("down_proj", "up_proj", "gate_proj")

    @staticmethod
    def is_quantized_linear(linear: Optional[nn.Module]) -> bool:
        """
        Detects `bitsandbytes` `Linear4bit` / `Params4bit` / `Linear8bitLt` / packed
        integer weights that cannot safely undergo in-place floating-point surgery.
        """
        if linear is None:
            return False

        cls_name = type(linear).__name__.lower()
        if any(tok in cls_name for tok in ("4bit", "8bit", "bnb", "quantlinear", "awq", "gptq", "fp4", "nf4")):
            return True

        if getattr(linear, "quant_state", None) is not None:
            return True

        weight = getattr(linear, "weight", None)
        if weight is None:
            return False

        w_cls_name = type(weight).__name__.lower()
        if any(tok in w_cls_name for tok in ("params4bit", "int8params", "4bit", "8bit", "nf4", "fp4")):
            return True

        if getattr(weight, "quant_state", None) is not None:
            return True

        if isinstance(weight, torch.Tensor):
            if not weight.is_floating_point():
                return True
            in_f = getattr(linear, "in_features", None)
            out_f = getattr(linear, "out_features", None)
            if (
                in_f is not None
                and out_f is not None
                and weight.dim() == 2
                and int(in_f) > 1
                and weight.shape[1] == 1
            ):
                return True

        return False

    @classmethod
    def inspect_decoder_layer(
        cls,
        layer: nn.Module,
        layer_idx: int,
        total_layers: Optional[int] = None,
    ) -> LayerArchitectureInfo:
        """Inspects a decoder layer for Gemma 4 vs. Llama architecture traits and quant guards."""
        idx = int(layer_idx)
        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)

        # 1. Sandwich norms (4-norm Gemma 4 block) & layer_scalar & QK-Norm
        has_sandwich_norm = all(
            getattr(layer, attr, None) is not None
            for attr in (
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            )
        )
        has_layer_scalar = getattr(layer, "layer_scalar", None) is not None
        has_qk_norm = attn is not None and (
            getattr(attn, "q_norm", None) is not None
            or getattr(attn, "k_norm", None) is not None
        )

        # 2. attention_k_eq_v detection (Gemma 4 Global layers omit v_proj and derive V from k_raw)
        attention_k_eq_v = False
        if attn is not None:
            if bool(getattr(attn, "attention_k_eq_v", False)) or bool(getattr(attn, "k_eq_v", False)):
                attention_k_eq_v = True
            elif bool(getattr(layer, "attention_k_eq_v", False)):
                attention_k_eq_v = True
            elif getattr(attn, "k_proj", None) is not None and getattr(attn, "v_proj", None) is None:
                attention_k_eq_v = True

        # 3. Heterogeneous Gemma 4 Global vs Local vs homogeneous Llama detection
        is_heterogeneous = False
        is_global_layer = True
        if attn is not None and hasattr(attn, "is_sliding"):
            is_heterogeneous = True
            is_global_layer = not bool(getattr(attn, "is_sliding"))
        elif attn is not None and hasattr(attn, "layer_type") and getattr(attn, "layer_type") is not None:
            is_heterogeneous = True
            l_type = str(getattr(attn, "layer_type")).lower()
            is_global_layer = l_type in ("full_attention", "full", "global")
        elif getattr(layer, "layer_type", getattr(layer, "attention_type", None)) is not None:
            is_heterogeneous = True
            l_type = str(getattr(layer, "layer_type", getattr(layer, "attention_type"))).lower()
            is_global_layer = l_type in ("full_attention", "full", "global")
        elif hasattr(layer, "is_global_layer") or (attn is not None and hasattr(attn, "is_global_layer")):
            is_heterogeneous = True
            is_global_layer = bool(
                getattr(layer, "is_global_layer", getattr(attn, "is_global_layer", True))
            )
        elif total_layers == 60:
            is_heterogeneous = True
            is_global_layer = Gemma4_31B_Spec.is_global_layer(idx, num_layers=60)
        else:
            is_heterogeneous = False
            is_global_layer = True

        # 4. Quantization scan across all attention & MLP linear projections
        quant_projs: List[str] = []
        if attn is not None:
            for pname in cls._ATTN_PROJECTIONS:
                mod = getattr(attn, pname, None)
                if mod is not None and cls.is_quantized_linear(mod):
                    quant_projs.append(f"self_attn.{pname}")
        if mlp is not None:
            for pname in cls._MLP_PROJECTIONS:
                mod = getattr(mlp, pname, None)
                if mod is not None and cls.is_quantized_linear(mod):
                    quant_projs.append(f"mlp.{pname}")

        # 5. Geometry (head_dim, num_heads, num_kv_heads, hidden_size, intermediate_size)
        q_proj = getattr(attn, "q_proj", None) if attn is not None else None
        k_proj = getattr(attn, "k_proj", None) if attn is not None else None
        o_proj = getattr(attn, "o_proj", None) if attn is not None else None
        down_proj = getattr(mlp, "down_proj", None) if mlp is not None else None

        q_in, q_out = _infer_linear_dims(q_proj)
        _, k_out = _infer_linear_dims(k_proj)
        o_in, o_out = _infer_linear_dims(o_proj)
        down_in, down_out = _infer_linear_dims(down_proj)

        hidden_size = q_in or o_out or down_out
        intermediate_size = down_in

        raw_head_dim = getattr(attn, "head_dim", None) if attn is not None else None
        raw_num_heads = (
            getattr(
                attn,
                "num_heads",
                getattr(attn, "num_q_heads", getattr(attn, "num_attention_heads", None)),
            )
            if attn is not None
            else None
        )
        raw_num_kv_heads = (
            getattr(
                attn,
                "num_key_value_heads",
                getattr(attn, "num_kv_heads", None),
            )
            if attn is not None
            else None
        )

        head_dim = int(raw_head_dim) if raw_head_dim is not None else 0
        if head_dim == 0 and attn is not None:
            q_norm = getattr(attn, "q_norm", None)
            if q_norm is not None and hasattr(q_norm, "weight") and isinstance(q_norm.weight, torch.Tensor):
                head_dim = int(q_norm.weight.numel())
        if head_dim == 0 and raw_num_heads is not None and int(raw_num_heads) > 0:
            proj_out = q_out or o_in
            if proj_out > 0 and proj_out % int(raw_num_heads) == 0:
                head_dim = proj_out // int(raw_num_heads)

        if raw_num_heads is not None:
            num_heads = int(raw_num_heads)
        elif head_dim > 0 and (q_out or o_in) > 0:
            num_heads = (q_out or o_in) // head_dim
        else:
            num_heads = 0

        if raw_num_kv_heads is not None:
            num_kv_heads = int(raw_num_kv_heads)
        elif head_dim > 0 and k_out > 0:
            num_kv_heads = k_out // head_dim
        else:
            num_kv_heads = 0

        # 6. p-RoPE configuration (d_rope, d_nope, prope_layout)
        raw_prf = (
            getattr(attn, "partial_rotary_factor", getattr(attn, "p_rope_ratio", None))
            if attn is not None
            else None
        )
        splitter_attr = getattr(attn, "splitter", None) if attn is not None else None
        if raw_prf is None and splitter_attr is not None:
            raw_prf = getattr(splitter_attr, "p_rope_ratio", None)

        if raw_prf is not None:
            partial_rotary_factor = float(raw_prf)
        elif is_global_layer and (is_heterogeneous or attention_k_eq_v or has_sandwich_norm):
            partial_rotary_factor = 0.25
        else:
            partial_rotary_factor = 1.0

        raw_layout = getattr(attn, "prope_layout", None) if attn is not None else None
        if raw_layout is None and splitter_attr is not None:
            raw_layout = getattr(splitter_attr, "layout", None)
        prope_layout: PRoPELayout = (
            "contiguous_prefix" if str(raw_layout) == "contiguous_prefix" else "hf_split_half"
        )

        if head_dim > 0:
            splitter = ProportionalRoPESubspaceSplitter(
                head_dim=head_dim,
                p_rope_ratio=partial_rotary_factor,
                layout=prope_layout,
            )
            d_rope = splitter.d_rope
            d_nope = splitter.d_nope
        else:
            d_rope = 0
            d_nope = 0

        return LayerArchitectureInfo(
            layer_idx=idx,
            total_layers=int(total_layers) if total_layers is not None else None,
            is_global_layer=bool(is_global_layer),
            is_heterogeneous=bool(is_heterogeneous),
            attention_k_eq_v=bool(attention_k_eq_v),
            has_sandwich_norm=bool(has_sandwich_norm),
            has_layer_scalar=bool(has_layer_scalar),
            has_qk_norm=bool(has_qk_norm),
            is_quantized_4bit=len(quant_projs) > 0,
            quantized_projections=tuple(quant_projs),
            head_dim=int(head_dim),
            num_heads=int(num_heads),
            num_kv_heads=int(num_kv_heads),
            d_rope=int(d_rope),
            d_nope=int(d_nope),
            partial_rotary_factor=float(partial_rotary_factor),
            prope_layout=prope_layout,
            hidden_size=int(hidden_size),
            intermediate_size=int(intermediate_size),
        )

    @classmethod
    def inspect_model(cls, model: nn.Module) -> List[LayerArchitectureInfo]:
        """Inspects every decoder layer of `model`."""
        layers = discover_decoder_layers(model)
        total = len(layers)
        return [cls.inspect_decoder_layer(lyr, i, total_layers=total) for i, lyr in enumerate(layers)]

    @classmethod
    def assert_editable_linear(
        cls,
        linear: Optional[nn.Module],
        name: str,
        *,
        allow_k_eq_v_mutation: bool = False,
        is_k_eq_v_k_proj: bool = False,
    ) -> None:
        """
        Validates that `linear` can safely undergo reversible in-place floating-point surgery.

        Raises:
            ValueError: If `linear` is 4-bit/8-bit quantized (`Params4bit`, `Linear4bit`, or
                non-floating-point weights) or if mutating `k_proj` on an `attention_k_eq_v=True`
                layer without explicit opt-in (`allow_k_eq_v_mutation=True`).
        """
        if linear is None:
            raise ValueError(f"Cannot perform surgery on '{name}': projection module is None.")

        if cls.is_quantized_linear(linear):
            w = getattr(linear, "weight", None)
            w_desc = f"{type(w).__name__}(dtype={getattr(w, 'dtype', None)})" if w is not None else "None"
            raise ValueError(
                f"In-place weight surgery is forbidden on quantized linear '{name}' "
                f"({type(linear).__name__}, weight={w_desc}). Packed 4-bit/8-bit weights "
                f"cannot be mutated slice-by-slice without corrupting block quantization "
                f"statistics; use a bfloat16 surgical forward-hook or low-rank adapter fallback instead."
            )

        if is_k_eq_v_k_proj and not allow_k_eq_v_mutation:
            raise ValueError(
                f"Unsafe in-place mutation of '{name}' on an `attention_k_eq_v=True` layer: "
                f"Gemma 4 Global layers tie Values directly to Keys (`V = v_norm(k_raw)`), so "
                f"mutating `k_proj` corrupts the Value stream. Use 'q_nope_subspace_steer' on "
                f"`self_attn.q_proj` instead, or pass `allow_k_eq_v_mutation=True` to override."
            )

        weight = getattr(linear, "weight", None)
        if not isinstance(weight, torch.Tensor) or not weight.is_floating_point():
            raise ValueError(
                f"Target projection '{name}' must expose a floating-point `.weight` tensor "
                f"for in-place surgery (got {type(weight).__name__})."
            )


# ============================================================================
# 3. Contrastive Neuron & p-RoPE Channel Attribution
# ============================================================================


@dataclass
class NeuronAttributionReport:
    """Contrastive MLP neuron attribution report for a single decoder layer."""

    layer_idx: int
    method: AttributionMethod
    d_ffn: int
    num_positive_tokens: int
    num_negative_tokens: int
    scores: torch.Tensor  # (d_ffn,) float32 CPU
    pos_mean: torch.Tensor  # (d_ffn,) float32 CPU
    neg_mean: torch.Tensor  # (d_ffn,) float32 CPU
    pos_std: torch.Tensor  # (d_ffn,) float32 CPU
    neg_std: torch.Tensor  # (d_ffn,) float32 CPU
    top_indices: List[int]
    top_scores: List[float]
    top_positive_indices: List[int]
    top_negative_indices: List[int]


@dataclass
class PRoPEChannelReport:
    """Contrastive p-RoPE (`q_nope`/`k_nope` vs `q_rope`/`k_rope`) attribution report."""

    layer_idx: int
    head_dim: int
    num_heads: int
    num_kv_heads: int
    d_rope: int
    d_nope: int
    p_rope_ratio: float
    prope_layout: PRoPELayout
    attention_k_eq_v: bool
    num_positive_tokens: int
    num_negative_tokens: int
    q_nope_scores: torch.Tensor  # (num_heads, d_nope) float32 CPU
    q_rope_scores: torch.Tensor  # (num_heads, d_rope) float32 CPU
    k_nope_scores: Optional[torch.Tensor]  # (num_kv_heads, d_nope) float32 CPU
    k_rope_scores: Optional[torch.Tensor]  # (num_kv_heads, d_rope) float32 CPU
    q_nope_energy: float
    q_rope_energy: float
    k_nope_energy: float
    k_rope_energy: float
    nope_energy_fraction: float
    q_nope_energy_fraction: float
    k_nope_energy_fraction: float
    top_q_nope_flat_indices: List[int]
    top_q_nope_head_channels: List[Tuple[int, int]]
    top_q_nope_row_indices: List[int]
    top_q_nope_channel_indices: List[int]
    top_k_nope_flat_indices: List[int]
    top_k_nope_head_channels: List[Tuple[int, int]]


class _RunningMomentAccumulator:
    """Exact float64 streaming first/second moment accumulator across batches."""

    def __init__(self, shape: Tuple[int, ...]):
        self.shape = tuple(int(s) for s in shape)
        self.sum_x = torch.zeros(self.shape, dtype=torch.float64)
        self.sum_x2 = torch.zeros(self.shape, dtype=torch.float64)
        self.count: int = 0

    def update(self, x: torch.Tensor) -> None:
        """Updates moments from `x` of shape `(N_tokens, *self.shape)`."""
        if x.numel() == 0:
            return
        xf = x.detach().to(device="cpu", dtype=torch.float64)
        self.sum_x += xf.sum(dim=0)
        self.sum_x2 += (xf * xf).sum(dim=0)
        self.count += int(xf.shape[0])

    def finalize(self) -> Tuple[torch.Tensor, torch.Tensor, int]:
        if self.count == 0:
            zeros = torch.zeros(self.shape, dtype=torch.float32)
            return zeros, zeros, 0
        mean = self.sum_x / float(self.count)
        var = torch.clamp(self.sum_x2 / float(self.count) - mean * mean, min=0.0)
        return mean.float(), torch.sqrt(var).float(), int(self.count)


def _normalize_batch_iterable(inputs: Any) -> List[Any]:
    """Normalizes a single Tensor/Mapping or a sequence of batches into a list of batches."""
    if isinstance(inputs, (torch.Tensor, Mapping)):
        return [inputs]
    if isinstance(inputs, (list, tuple)):
        if len(inputs) == 0:
            raise ValueError("Input batch sequence must be non-empty.")
        return list(inputs)
    return [inputs]


def _run_forward_batches(
    model: nn.Module,
    inputs: Any,
    forward_fn: Optional[Callable[[nn.Module, Any], Any]] = None,
) -> None:
    batches = _normalize_batch_iterable(inputs)
    with torch.no_grad():
        for batch in batches:
            if forward_fn is not None:
                forward_fn(model, batch)
            elif isinstance(batch, Mapping):
                if "use_cache" not in batch:
                    try:
                        model(**batch, use_cache=False)
                    except TypeError:
                        model(**batch)
                else:
                    model(**batch)
            else:
                model(batch)


def _resolve_target_layer_indices(
    model: nn.Module,
    layer_indices: Optional[Sequence[int]] = None,
    *,
    prefer_global_on_heterogeneous: bool = False,
) -> Tuple[nn.ModuleList, List[int], Dict[int, LayerArchitectureInfo]]:
    layers = discover_decoder_layers(model)
    total = len(layers)
    if total == 0:
        raise ValueError("Model has zero decoder layers.")

    infos = {
        i: Gemma4ArchitectureGuard.inspect_decoder_layer(layers[i], i, total_layers=total)
        for i in range(total)
    }

    if layer_indices is not None:
        resolved: List[int] = []
        seen = set()
        for raw_idx in layer_indices:
            idx = int(raw_idx)
            if idx < 0:
                idx = total + idx
            if idx < 0 or idx >= total:
                raise IndexError(f"Layer index {raw_idx} out of range for model with {total} layers.")
            if idx not in seen:
                resolved.append(idx)
                seen.add(idx)
        return layers, resolved, infos

    if total == 60:
        global_list = [i for i in range(total) if infos[i].is_global_layer]
        return layers, (global_list if global_list else list(GLOBAL_LAYER_INDICES)), infos

    if prefer_global_on_heterogeneous and any(info.is_heterogeneous for info in infos.values()):
        global_list = [i for i in range(total) if infos[i].is_global_layer]
        if global_list:
            return layers, global_list, infos

    return layers, list(range(total)), infos


def _extract_token_slice(
    tensor: torch.Tensor,
    token_positions: Literal["all", "last"] = "all",
) -> torch.Tensor:
    """Flattens leading `(B, S, ...)` dims to `(N_tokens, ...)` with optional last-token slice."""
    if tensor.dim() == 1:
        return tensor.unsqueeze(0)
    if tensor.dim() == 2:
        return tensor[-1:, :] if token_positions == "last" else tensor
    if token_positions == "last":
        # (B, S, ...) -> (B, ...)
        return tensor[:, -1, ...].reshape(-1, *tensor.shape[2:])
    return tensor.reshape(-1, *tensor.shape[2:])


class NeuronSurgeryLocalizer:
    """
    Contrastive neuron and `p-RoPE` semantic-channel attribution engine.

    Supports both:
      - Vision-ablation hallucination localization (blueprint-conditioned batch vs.
        blank-image-conditioned batch), and
      - Layer-29 answerability / abstention localization (answerable vs. unanswerable).
    """

    @staticmethod
    def localize_mlp_neurons(
        model: nn.Module,
        positive_inputs: Any,
        negative_inputs: Any,
        *,
        layer_indices: Optional[Sequence[int]] = None,
        top_k: int = 32,
        method: AttributionMethod = "mean_diff",
        selection: SelectionMode = "abs",
        token_positions: Literal["all", "last"] = "all",
        eps: float = 1e-6,
        forward_fn: Optional[Callable[[nn.Module, Any], Any]] = None,
    ) -> Dict[int, NeuronAttributionReport]:
        """
        Hooks `layer.mlp.down_proj` pre-forward inputs `z_mlp = act(gate_proj(x)) * up_proj(x)`
        across selected layers and ranks contrastive neurons between `positive_inputs`
        and `negative_inputs`.
        """
        if method not in ("mean_diff", "cohen_d", "abs_ratio"):
            raise ValueError(f"Unsupported attribution method: {method!r}")
        if selection not in ("abs", "positive", "negative"):
            raise ValueError(f"Unsupported selection mode: {selection!r}")

        layers, target_layers, _ = _resolve_target_layer_indices(
            model, layer_indices=layer_indices, prefer_global_on_heterogeneous=False
        )

        # Verify down_proj exists on target layers and prepare phase accumulators
        down_projs: Dict[int, nn.Module] = {}
        for li in target_layers:
            mlp = getattr(layers[li], "mlp", None)
            down = getattr(mlp, "down_proj", None) if mlp is not None else None
            if down is not None:
                down_projs[li] = down

        if not down_projs:
            raise AttributeError("No `mlp.down_proj` modules found on target decoder layers.")

        pos_acc: Dict[int, Optional[_RunningMomentAccumulator]] = {li: None for li in down_projs}
        neg_acc: Dict[int, Optional[_RunningMomentAccumulator]] = {li: None for li in down_projs}
        active_phase: List[str] = ["pos"]
        handles: List[Any] = []

        def _make_pre_hook(li: int) -> Callable[..., None]:
            def _hook(_mod: nn.Module, inputs: Tuple[Any, ...]) -> None:
                if not inputs or not isinstance(inputs[0], torch.Tensor):
                    return
                z = _extract_token_slice(inputs[0], token_positions=token_positions)
                if z.dim() != 2:
                    z = z.reshape(-1, z.shape[-1])
                d_ffn = int(z.shape[-1])
                store = pos_acc if active_phase[0] == "pos" else neg_acc
                acc = store[li]
                if acc is None:
                    acc = _RunningMomentAccumulator((d_ffn,))
                    store[li] = acc
                acc.update(z)

            return _hook

        try:
            for li, down in down_projs.items():
                handles.append(down.register_forward_pre_hook(_make_pre_hook(li)))

            active_phase[0] = "pos"
            _run_forward_batches(model, positive_inputs, forward_fn=forward_fn)

            active_phase[0] = "neg"
            _run_forward_batches(model, negative_inputs, forward_fn=forward_fn)
        finally:
            for h in handles:
                h.remove()

        reports: Dict[int, NeuronAttributionReport] = {}
        eps_f = float(max(eps, 1e-12))

        for li in sorted(down_projs.keys()):
            pa = pos_acc[li]
            na = neg_acc[li]
            if pa is None or na is None:
                raise RuntimeError(
                    f"Layer {li} `mlp.down_proj` did not receive activations during both "
                    f"positive and negative forward passes."
                )
            mu_pos, std_pos, n_pos = pa.finalize()
            mu_neg, std_neg, n_neg = na.finalize()
            d_ffn = int(mu_pos.numel())

            if method == "mean_diff":
                scores = mu_pos - mu_neg
            elif method == "cohen_d":
                pooled_std = torch.sqrt(0.5 * (std_pos * std_pos + std_neg * std_neg) + eps_f)
                scores = (mu_pos - mu_neg) / pooled_std
            else:  # "abs_ratio"
                ratio_eps = max(eps_f, 1e-3)
                scores = (mu_pos.abs() + ratio_eps) / (mu_neg.abs() + ratio_eps)

            k_eff = max(0, min(int(top_k), d_ffn))
            if k_eff == 0:
                top_idx: List[int] = []
                top_pos: List[int] = []
                top_neg: List[int] = []
            else:
                if method == "abs_ratio":
                    rank_abs = torch.maximum(scores, 1.0 / scores.clamp(min=1e-12))
                    rank_pos = scores
                    rank_neg = 1.0 / scores.clamp(min=1e-12)
                else:
                    rank_abs = scores.abs()
                    rank_pos = scores
                    rank_neg = -scores

                if selection == "positive":
                    rank_metric = rank_pos
                elif selection == "negative":
                    rank_metric = rank_neg
                else:
                    rank_metric = rank_abs

                top_idx = torch.topk(rank_metric, k=k_eff, largest=True, sorted=True).indices.tolist()
                top_pos = torch.topk(rank_pos, k=k_eff, largest=True, sorted=True).indices.tolist()
                top_neg = torch.topk(rank_neg, k=k_eff, largest=True, sorted=True).indices.tolist()

            reports[li] = NeuronAttributionReport(
                layer_idx=li,
                method=method,
                d_ffn=d_ffn,
                num_positive_tokens=n_pos,
                num_negative_tokens=n_neg,
                scores=scores,
                pos_mean=mu_pos,
                neg_mean=mu_neg,
                pos_std=std_pos,
                neg_std=std_neg,
                top_indices=top_idx,
                top_scores=[float(scores[idx].item()) for idx in top_idx],
                top_positive_indices=top_pos,
                top_negative_indices=top_neg,
            )

        return reports

    @staticmethod
    def localize_prope_channels(
        model: nn.Module,
        positive_inputs: Any,
        negative_inputs: Any,
        *,
        layer_indices: Optional[Sequence[int]] = None,
        p_rope_ratio: float = 0.25,
        prope_layout: PRoPELayout = "hf_split_half",
        top_k: int = 32,
        token_positions: Literal["all", "last"] = "all",
        forward_fn: Optional[Callable[[nn.Module, Any], Any]] = None,
    ) -> Dict[int, PRoPEChannelReport]:
        """
        Attributes contrastive query/key activation shifts strictly inside the `1 - p_rope_ratio`
        (75% on Gemma 4 Global layers) semantic `q_nope` / `k_nope` subspace vs. the `p_rope_ratio`
        (25%) rotary `q_rope` / `k_rope` subspace using `ProportionalRoPESubspaceSplitter`.

        Hooks `self_attn.q_proj` and `self_attn.k_proj` outputs directly (pre-QK-Norm, pre-RoPE)
        so there is zero RMSNorm denominator or rotary phase cross-talk between `nope` and `rope`.
        """
        layers, target_layers, infos = _resolve_target_layer_indices(
            model, layer_indices=layer_indices, prefer_global_on_heterogeneous=True
        )

        # Build per-layer splitters and hook targets
        splitters: Dict[int, ProportionalRoPESubspaceSplitter] = {}
        hook_specs: Dict[int, Tuple[nn.Module, Optional[nn.Module], int, int, int]] = {}
        for li in target_layers:
            attn = getattr(layers[li], "self_attn", None)
            if attn is None:
                continue
            q_proj = getattr(attn, "q_proj", None)
            k_proj = getattr(attn, "k_proj", None)
            if q_proj is None:
                continue
            info = infos[li]
            head_dim = info.head_dim
            num_heads = info.num_heads
            num_kv_heads = info.num_kv_heads
            if head_dim <= 0 or num_heads <= 0:
                raise ValueError(
                    f"Layer {li} has unresolved attention geometry "
                    f"(head_dim={head_dim}, num_heads={num_heads})."
                )
            splitters[li] = ProportionalRoPESubspaceSplitter(
                head_dim=head_dim,
                p_rope_ratio=float(p_rope_ratio),
                layout=prope_layout,
            )
            hook_specs[li] = (q_proj, k_proj, head_dim, num_heads, num_kv_heads)

        if not hook_specs:
            raise AttributeError("No `self_attn.q_proj` modules found on target decoder layers.")

        q_rope_pos: Dict[int, _RunningMomentAccumulator] = {}
        q_nope_pos: Dict[int, _RunningMomentAccumulator] = {}
        q_rope_neg: Dict[int, _RunningMomentAccumulator] = {}
        q_nope_neg: Dict[int, _RunningMomentAccumulator] = {}
        k_rope_pos: Dict[int, _RunningMomentAccumulator] = {}
        k_nope_pos: Dict[int, _RunningMomentAccumulator] = {}
        k_rope_neg: Dict[int, _RunningMomentAccumulator] = {}
        k_nope_neg: Dict[int, _RunningMomentAccumulator] = {}

        for li, (_, k_proj, _, num_heads, num_kv_heads) in hook_specs.items():
            sp = splitters[li]
            q_rope_pos[li] = _RunningMomentAccumulator((num_heads, sp.d_rope))
            q_nope_pos[li] = _RunningMomentAccumulator((num_heads, sp.d_nope))
            q_rope_neg[li] = _RunningMomentAccumulator((num_heads, sp.d_rope))
            q_nope_neg[li] = _RunningMomentAccumulator((num_heads, sp.d_nope))
            if k_proj is not None and num_kv_heads > 0:
                k_rope_pos[li] = _RunningMomentAccumulator((num_kv_heads, sp.d_rope))
                k_nope_pos[li] = _RunningMomentAccumulator((num_kv_heads, sp.d_nope))
                k_rope_neg[li] = _RunningMomentAccumulator((num_kv_heads, sp.d_rope))
                k_nope_neg[li] = _RunningMomentAccumulator((num_kv_heads, sp.d_nope))

        active_phase: List[str] = ["pos"]
        handles: List[Any] = []

        def _make_proj_hook(li: int, is_q: bool, n_heads: int, h_dim: int) -> Callable[..., None]:
            sp = splitters[li]

            def _hook(_mod: nn.Module, _inputs: Tuple[Any, ...], output: Any) -> None:
                t = output[0] if isinstance(output, tuple) else output
                if not isinstance(t, torch.Tensor):
                    return
                flat_tok = _extract_token_slice(t, token_positions=token_positions)
                x_4d = flat_tok.reshape(-1, n_heads, h_dim)
                x_rope, x_nope = sp.split(x_4d, layout_override=prope_layout)
                if is_q:
                    if active_phase[0] == "pos":
                        q_rope_pos[li].update(x_rope)
                        q_nope_pos[li].update(x_nope)
                    else:
                        q_rope_neg[li].update(x_rope)
                        q_nope_neg[li].update(x_nope)
                else:
                    if active_phase[0] == "pos":
                        k_rope_pos[li].update(x_rope)
                        k_nope_pos[li].update(x_nope)
                    else:
                        k_rope_neg[li].update(x_rope)
                        k_nope_neg[li].update(x_nope)

            return _hook

        try:
            for li, (q_proj, k_proj, head_dim, num_heads, num_kv_heads) in hook_specs.items():
                handles.append(
                    q_proj.register_forward_hook(_make_proj_hook(li, True, num_heads, head_dim))
                )
                if k_proj is not None and num_kv_heads > 0:
                    handles.append(
                        k_proj.register_forward_hook(_make_proj_hook(li, False, num_kv_heads, head_dim))
                    )

            active_phase[0] = "pos"
            _run_forward_batches(model, positive_inputs, forward_fn=forward_fn)

            active_phase[0] = "neg"
            _run_forward_batches(model, negative_inputs, forward_fn=forward_fn)
        finally:
            for h in handles:
                h.remove()

        reports: Dict[int, PRoPEChannelReport] = {}
        for li in sorted(hook_specs.keys()):
            _, k_proj, head_dim, num_heads, num_kv_heads = hook_specs[li]
            sp = splitters[li]
            _, nope_local = prope_subspace_indices(
                head_dim, p_rope_ratio=float(p_rope_ratio), layout=prope_layout
            )

            qr_p, _, n_pos = q_rope_pos[li].finalize()
            qn_p, _, _ = q_nope_pos[li].finalize()
            qr_n, _, n_neg = q_rope_neg[li].finalize()
            qn_n, _, _ = q_nope_neg[li].finalize()
            if n_pos == 0 or n_neg == 0:
                raise RuntimeError(
                    f"Layer {li} `self_attn.q_proj` did not receive activations in both phases."
                )

            q_rope_delta = qr_p - qr_n  # (H_q, d_rope)
            q_nope_delta = qn_p - qn_n  # (H_q, d_nope)
            q_rope_energy = float((q_rope_delta * q_rope_delta).sum().item())
            q_nope_energy = float((q_nope_delta * q_nope_delta).sum().item())

            k_rope_delta: Optional[torch.Tensor] = None
            k_nope_delta: Optional[torch.Tensor] = None
            k_rope_energy = 0.0
            k_nope_energy = 0.0
            top_k_flat: List[int] = []
            top_k_hc: List[Tuple[int, int]] = []

            if k_proj is not None and li in k_nope_pos:
                kr_p, _, _ = k_rope_pos[li].finalize()
                kn_p, _, _ = k_nope_pos[li].finalize()
                kr_n, _, _ = k_rope_neg[li].finalize()
                kn_n, _, _ = k_nope_neg[li].finalize()
                k_rope_delta = kr_p - kr_n
                k_nope_delta = kn_p - kn_n
                k_rope_energy = float((k_rope_delta * k_rope_delta).sum().item())
                k_nope_energy = float((k_nope_delta * k_nope_delta).sum().item())

                k_flat_abs = k_nope_delta.abs().reshape(-1)
                kk = max(0, min(int(top_k), int(k_flat_abs.numel())))
                if kk > 0:
                    top_k_flat = torch.topk(k_flat_abs, k=kk, largest=True, sorted=True).indices.tolist()
                    top_k_hc = [(f // sp.d_nope, f % sp.d_nope) for f in top_k_flat]

            q_total = q_nope_energy + q_rope_energy
            k_total = k_nope_energy + k_rope_energy
            all_total = q_total + k_total

            q_nope_frac = (q_nope_energy / q_total) if q_total > 0.0 else 0.0
            k_nope_frac = (k_nope_energy / k_total) if k_total > 0.0 else 0.0
            nope_frac = ((q_nope_energy + k_nope_energy) / all_total) if all_total > 0.0 else 0.0

            q_flat_abs = q_nope_delta.abs().reshape(-1)
            kq = max(0, min(int(top_k), int(q_flat_abs.numel())))
            if kq > 0:
                top_q_flat = torch.topk(q_flat_abs, k=kq, largest=True, sorted=True).indices.tolist()
                top_q_hc = [(f // sp.d_nope, f % sp.d_nope) for f in top_q_flat]
                top_q_rows = [h * head_dim + nope_local[c] for h, c in top_q_hc]
            else:
                top_q_flat = []
                top_q_hc = []
                top_q_rows = []

            # Head-aggregated local nope channel ranking (0 .. d_nope - 1)
            chan_mag = torch.sqrt((q_nope_delta * q_nope_delta).mean(dim=0))
            kc = max(0, min(int(top_k), sp.d_nope))
            top_q_chan = (
                torch.topk(chan_mag, k=kc, largest=True, sorted=True).indices.tolist() if kc > 0 else []
            )

            reports[li] = PRoPEChannelReport(
                layer_idx=li,
                head_dim=head_dim,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                d_rope=sp.d_rope,
                d_nope=sp.d_nope,
                p_rope_ratio=float(p_rope_ratio),
                prope_layout=prope_layout,
                attention_k_eq_v=infos[li].attention_k_eq_v,
                num_positive_tokens=n_pos,
                num_negative_tokens=n_neg,
                q_nope_scores=q_nope_delta,
                q_rope_scores=q_rope_delta,
                k_nope_scores=k_nope_delta,
                k_rope_scores=k_rope_delta,
                q_nope_energy=q_nope_energy,
                q_rope_energy=q_rope_energy,
                k_nope_energy=k_nope_energy,
                k_rope_energy=k_rope_energy,
                nope_energy_fraction=nope_frac,
                q_nope_energy_fraction=q_nope_frac,
                k_nope_energy_fraction=k_nope_frac,
                top_q_nope_flat_indices=top_q_flat,
                top_q_nope_head_channels=top_q_hc,
                top_q_nope_row_indices=top_q_rows,
                top_q_nope_channel_indices=top_q_chan,
                top_k_nope_flat_indices=top_k_flat,
                top_k_nope_head_channels=top_k_hc,
            )

        return reports


# ============================================================================
# 4. Reversible, Norm-Safe Surgical Patching
# ============================================================================


@dataclass
class SurgicalEdit:
    """
    Declarative, Gemma-4-safe surgical weight edit.

    Kinds:
      1. `"mlp_column_dampen"`:
         Scales selected columns `indices` of `mlp.down_proj.weight` by `scale` (or per-index `scales`).
         Because `down_proj` sums columns *before* `post_feedforward_layernorm`, directional column
         dampening shifts the residual contribution direction cleanly without Sandwich RMSNorm cancellation.
      2. `"q_nope_subspace_steer"`:
         Scales selected `q_nope` rows (when `direction is None`) OR applies a rank-k orthogonal
         projector `I - (1 - scale) U U^T` strictly inside the `q_nope` rows of `self_attn.q_proj`
         (when `direction` is provided). Leaves `q_rope` and `k_proj`/`V` 0.0 bit-identical.
      3. `"residual_subspace_project"`:
         Applies `W <- (I - (1 - scale) U U^T) W` (and `b <- (I - (1 - scale) U U^T) b` if present)
         to `self_attn.o_proj` or `mlp.down_proj`, attenuating/cancelling the span of `direction`
         while preserving norms on its orthogonal complement.
    """

    layer_idx: int
    kind: SurgicalEditKind
    target: Optional[str] = None
    indices: Optional[List[int]] = None
    scale: float = 0.0
    scales: Optional[List[float]] = None
    direction: Optional[torch.Tensor] = None
    p_rope_ratio: float = 0.25
    prope_layout: PRoPELayout = "hf_split_half"
    index_space: IndexSpace = "q_proj_row"
    head_indices: Optional[List[int]] = None
    description: str = ""

    def resolved_target(self) -> str:
        if self.target is not None:
            return str(self.target)
        if self.kind == "mlp_column_dampen":
            return "mlp.down_proj"
        if self.kind == "q_nope_subspace_steer":
            return "self_attn.q_proj"
        if self.kind == "residual_subspace_project":
            return "self_attn.o_proj"
        raise ValueError(f"Unknown surgical edit kind: {self.kind!r}")


@dataclass
class SurgicalPatchPlan:
    """Collection of validated, serializable surgical edits."""

    edits: List[SurgicalEdit] = field(default_factory=list)
    name: str = "darksnail_neuron_surgery_patch"
    model_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_edit(self, edit: SurgicalEdit) -> "SurgicalPatchPlan":
        self.edits.append(edit)
        return self

    def layer_indices(self) -> List[int]:
        return sorted({int(e.layer_idx) for e in self.edits})

    def summary(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for e in self.edits:
            counts[e.kind] = counts.get(e.kind, 0) + 1
        return {
            "name": self.name,
            "model_id": self.model_id,
            "num_edits": len(self.edits),
            "layers": self.layer_indices(),
            "kinds": counts,
        }


@dataclass
class _WeightSliceBackup:
    """Minimal exact backup of ONLY the modified slice of a linear projection."""

    module_path: str
    module: nn.Module
    axis: Literal["cols", "rows", "full"]
    indices: Optional[torch.Tensor]  # CPU int64 index tensor for "cols" / "rows"
    weight_backup: torch.Tensor
    bias_backup: Optional[torch.Tensor] = None


@dataclass
class SurgicalInterventionHandle:
    """Handle returned by `apply_neuron_surgery`, enabling bit-exact `revert_neuron_surgery`."""

    plan: SurgicalPatchPlan
    backups: List[_WeightSliceBackup] = field(default_factory=list)
    applied: bool = True
    reverted: bool = False
    num_modified_elements: int = 0
    modified_modules: List[str] = field(default_factory=list)
    backup_bytes: int = 0


def _resolve_projection_on_layer(layer: nn.Module, target: str, layer_idx: int) -> nn.Module:
    parts = target.split(".")
    cur: Any = layer
    for p in parts:
        if not hasattr(cur, p):
            raise AttributeError(
                f"Decoder layer {layer_idx} has no submodule '{target}' (missing '{p}')."
            )
        cur = getattr(cur, p)
    if cur is None:
        raise ValueError(f"Decoder layer {layer_idx} submodule '{target}' is None.")
    return cur


def _orthonormal_basis_columns(direction: torch.Tensor, expected_dim: int) -> torch.Tensor:
    """
    Converts a 1D `(expected_dim,)` or 2D `(k, expected_dim)` / `(expected_dim, k)`
    direction tensor into an exact float64 column-orthonormal basis `U` of shape `(expected_dim, r)`
    with `U^T U = I_r`.
    """
    t = direction.detach().to(device="cpu", dtype=torch.float64)
    if t.dim() == 1:
        if t.shape[0] != expected_dim:
            raise ValueError(
                f"Direction vector length {t.shape[0]} does not match target dim {expected_dim}."
            )
        mat = t.unsqueeze(1)  # (expected_dim, 1)
    elif t.dim() == 2:
        if t.shape[1] == expected_dim and t.shape[0] != expected_dim:
            mat = t.t().contiguous()
        elif t.shape[0] == expected_dim and t.shape[1] != expected_dim:
            mat = t.contiguous()
        elif t.shape[0] == expected_dim and t.shape[1] == expected_dim:
            mat = t.t().contiguous()
        else:
            raise ValueError(
                f"Direction matrix shape {tuple(t.shape)} incompatible with target dim {expected_dim}."
            )
    else:
        raise ValueError(f"Direction tensor must be 1D or 2D, got shape {tuple(t.shape)}.")

    # SVD yields exact orthonormal column basis even for rank-deficient inputs
    u_mat, s_vals, _ = torch.linalg.svd(mat, full_matrices=False)
    if s_vals.numel() == 0 or float(s_vals.max().item()) <= 1e-12:
        raise ValueError("Direction tensor has near-zero norm and cannot define a projection subspace.")
    tol = 1e-10 * float(s_vals.max().item())
    keep = s_vals > tol
    return u_mat[:, keep].contiguous()  # (expected_dim, r) float64


def _resolve_q_nope_rows_for_edit(
    edit: SurgicalEdit,
    info: LayerArchitectureInfo,
    q_out: int,
) -> Tuple[List[int], List[int], List[int], List[int]]:
    """
    Validates and returns `(target_rows, active_heads, rope_local, nope_local)` for
    `"q_nope_subspace_steer"`, guaranteeing zero intersection with `q_rope` rows.
    """
    head_dim = info.head_dim
    num_heads = info.num_heads
    if head_dim <= 0 or num_heads <= 0 or num_heads * head_dim != q_out:
        raise ValueError(
            f"Layer {edit.layer_idx} has inconsistent q_proj geometry: "
            f"q_out={q_out}, num_heads={num_heads}, head_dim={head_dim}."
        )

    rope_local, nope_local = prope_subspace_indices(
        head_dim, p_rope_ratio=float(edit.p_rope_ratio), layout=edit.prope_layout
    )
    d_nope = len(nope_local)
    if d_nope == 0:
        raise ValueError(
            f"Layer {edit.layer_idx} has d_nope=0 for p_rope_ratio={edit.p_rope_ratio}; "
            f"cannot perform q_nope_subspace_steer."
        )

    active_heads = (
        list(range(num_heads))
        if edit.head_indices is None
        else [int(h) for h in edit.head_indices]
    )
    for h in active_heads:
        if h < 0 or h >= num_heads:
            raise ValueError(f"head index {h} out of range [0, {num_heads}).")

    all_rope_rows = {h * head_dim + r for h in range(num_heads) for r in rope_local}
    all_nope_rows = {h * head_dim + c for h in range(num_heads) for c in nope_local}

    if edit.direction is not None:
        # Subspace projector mode across active heads' q_nope rows
        rows = prope_flat_row_indices(
            num_heads=num_heads,
            head_dim=head_dim,
            p_rope_ratio=float(edit.p_rope_ratio),
            layout=edit.prope_layout,
            head_indices=active_heads,
        )
        return rows, active_heads, rope_local, nope_local

    # Channel scaling mode: requires explicit indices
    if not edit.indices:
        raise ValueError(
            f"'q_nope_subspace_steer' on layer {edit.layer_idx} requires either `indices` "
            f"or `direction`."
        )

    if edit.index_space == "q_proj_row":
        rows = [int(r) for r in edit.indices]
        for r in rows:
            if r < 0 or r >= q_out:
                raise ValueError(f"q_proj row index {r} out of range [0, {q_out}).")
            if r in all_rope_rows or r not in all_nope_rows:
                raise ValueError(
                    f"q_proj row index {r} lies inside the rotary `q_rope` subspace "
                    f"(layout={edit.prope_layout}, p_rope_ratio={edit.p_rope_ratio}). "
                    f"`q_nope_subspace_steer` strictly forbids mutating rotary channels."
                )
        return rows, active_heads, rope_local, nope_local
    elif edit.index_space == "nope_flat":
        rows = []
        max_flat = num_heads * d_nope
        for f_idx in edit.indices:
            fi = int(f_idx)
            if fi < 0 or fi >= max_flat:
                raise ValueError(f"nope_flat index {fi} out of range [0, {max_flat}).")
            h = fi // d_nope
            c = fi % d_nope
            rows.append(h * head_dim + nope_local[c])
        return rows, active_heads, rope_local, nope_local
    elif edit.index_space == "nope_channel":
        rows = prope_flat_row_indices(
            num_heads=num_heads,
            head_dim=head_dim,
            p_rope_ratio=float(edit.p_rope_ratio),
            layout=edit.prope_layout,
            head_indices=active_heads,
            nope_channel_indices=edit.indices,
        )
        return rows, active_heads, rope_local, nope_local
    else:
        raise ValueError(f"Unsupported index_space: {edit.index_space!r}")


def _validate_plan_against_model(
    model: nn.Module,
    plan: SurgicalPatchPlan,
    *,
    allow_k_eq_v_mutation: bool = False,
) -> Tuple[nn.ModuleList, Dict[int, LayerArchitectureInfo]]:
    layers = discover_decoder_layers(model)
    total = len(layers)
    infos: Dict[int, LayerArchitectureInfo] = {}

    for edit in plan.edits:
        idx = int(edit.layer_idx)
        if idx < 0:
            idx = total + idx
        if idx < 0 or idx >= total:
            raise IndexError(f"Edit layer_idx {edit.layer_idx} out of range [0, {total}).")

        if idx not in infos:
            infos[idx] = Gemma4ArchitectureGuard.inspect_decoder_layer(
                layers[idx], idx, total_layers=total
            )
        info = infos[idx]
        target = edit.resolved_target()
        proj = _resolve_projection_on_layer(layers[idx], target, idx)

        is_k_eq_v_k = info.attention_k_eq_v and target.endswith("k_proj")
        Gemma4ArchitectureGuard.assert_editable_linear(
            proj,
            f"layers.{idx}.{target}",
            allow_k_eq_v_mutation=allow_k_eq_v_mutation,
            is_k_eq_v_k_proj=is_k_eq_v_k,
        )

        w_shape = tuple(proj.weight.shape)
        if edit.kind == "mlp_column_dampen":
            if not edit.indices:
                raise ValueError(f"'mlp_column_dampen' on layer {idx} requires non-empty `indices`.")
            d_ffn = w_shape[1]
            for c in edit.indices:
                if int(c) < 0 or int(c) >= d_ffn:
                    raise ValueError(f"MLP column index {c} out of range [0, {d_ffn}).")
            if edit.scales is not None and len(edit.scales) != len(edit.indices):
                raise ValueError(
                    f"Length of `scales` ({len(edit.scales)}) must match `indices` ({len(edit.indices)})."
                )
        elif edit.kind == "q_nope_subspace_steer":
            if target != "self_attn.q_proj":
                raise ValueError(
                    f"'q_nope_subspace_steer' must target 'self_attn.q_proj' (never k_proj/v_proj), "
                    f"got {target!r}."
                )
            rows, active_heads, _, nope_local = _resolve_q_nope_rows_for_edit(
                edit, info, q_out=w_shape[0]
            )
            if edit.direction is not None:
                d_nope = len(nope_local)
                expected_full = len(active_heads) * d_nope
                d_t = edit.direction
                if d_t.dim() == 1:
                    dim_ok = d_t.shape[0] in (d_nope, expected_full)
                elif d_t.dim() == 2:
                    dim_ok = (
                        d_t.shape[0] in (d_nope, expected_full)
                        or d_t.shape[1] in (d_nope, expected_full)
                    )
                else:
                    dim_ok = False
                if not dim_ok:
                    raise ValueError(
                        f"q_nope direction shape {tuple(d_t.shape)} must match per-head d_nope={d_nope} "
                        f"or active full q_nope dim={expected_full}."
                    )
            elif edit.scales is not None and len(edit.scales) != len(rows):
                raise ValueError(
                    f"Length of `scales` ({len(edit.scales)}) must match resolved q_nope rows ({len(rows)})."
                )
        elif edit.kind == "residual_subspace_project":
            if target not in ("self_attn.o_proj", "mlp.down_proj"):
                raise ValueError(
                    f"'residual_subspace_project' target must be 'self_attn.o_proj' or 'mlp.down_proj', "
                    f"got {target!r}."
                )
            if edit.direction is None:
                raise ValueError(
                    f"'residual_subspace_project' on layer {idx} requires a `direction` tensor."
                )
            _orthonormal_basis_columns(edit.direction, expected_dim=w_shape[0])
        else:
            raise ValueError(f"Unsupported surgical edit kind: {edit.kind!r}")

    return layers, infos


def apply_neuron_surgery(
    model: nn.Module,
    plan: SurgicalPatchPlan,
    *,
    allow_k_eq_v_mutation: bool = False,
) -> SurgicalInterventionHandle:
    """
    Validates and applies all edits in `plan` to `model` in-place while saving exact
    cloned backups of ONLY the modified weight slices for bit-exact reversion.

    If validation fails, `model` is untouched. If an unexpected runtime error occurs
    mid-application, all already-applied slices are rolled back automatically.
    """
    layers, infos = _validate_plan_against_model(
        model, plan, allow_k_eq_v_mutation=allow_k_eq_v_mutation
    )

    handle = SurgicalInterventionHandle(plan=plan, applied=False, reverted=False)
    total = len(layers)

    try:
        with torch.no_grad():
            for edit in plan.edits:
                idx = int(edit.layer_idx)
                if idx < 0:
                    idx = total + idx
                info = infos[idx]
                target = edit.resolved_target()
                module_path = f"layers.{idx}.{target}"
                proj = _resolve_projection_on_layer(layers[idx], target, idx)
                weight = proj.weight
                bias = getattr(proj, "bias", None)
                dev = weight.device
                orig_dtype = weight.dtype

                if edit.kind == "mlp_column_dampen":
                    assert edit.indices is not None
                    # Deduplicate while preserving order so backup/write is deterministic
                    col_list: List[int] = []
                    scale_list: List[float] = []
                    seen_cols: Dict[int, int] = {}
                    raw_scales = (
                        [float(s) for s in edit.scales]
                        if edit.scales is not None
                        else [float(edit.scale)] * len(edit.indices)
                    )
                    for c, sc in zip(edit.indices, raw_scales):
                        ci = int(c)
                        if ci in seen_cols:
                            scale_list[seen_cols[ci]] *= sc
                        else:
                            seen_cols[ci] = len(col_list)
                            col_list.append(ci)
                            scale_list.append(sc)

                    col_idx_cpu = torch.tensor(col_list, dtype=torch.long)
                    col_idx_dev = col_idx_cpu.to(device=dev)

                    w_slice = weight[:, col_idx_dev].detach().clone()
                    handle.backups.append(
                        _WeightSliceBackup(
                            module_path=module_path,
                            module=proj,
                            axis="cols",
                            indices=col_idx_cpu,
                            weight_backup=w_slice,
                            bias_backup=None,
                        )
                    )
                    handle.num_modified_elements += int(w_slice.numel())
                    handle.backup_bytes += int(w_slice.numel() * w_slice.element_size())

                    scale_vec = torch.tensor(scale_list, dtype=torch.float64, device=dev).unsqueeze(0)
                    w_updated = (w_slice.to(dtype=torch.float64) * scale_vec).to(dtype=orig_dtype)
                    weight[:, col_idx_dev] = w_updated
                    handle.modified_modules.append(module_path)

                elif edit.kind == "q_nope_subspace_steer":
                    rows, active_heads, _, nope_local = _resolve_q_nope_rows_for_edit(
                        edit, info, q_out=int(weight.shape[0])
                    )
                    d_nope = len(nope_local)

                    if edit.direction is None:
                        # Row scaling strictly inside q_nope
                        row_list: List[int] = []
                        scale_list = []
                        seen_rows: Dict[int, int] = {}
                        raw_scales = (
                            [float(s) for s in edit.scales]
                            if edit.scales is not None
                            else [float(edit.scale)] * len(rows)
                        )
                        for r, sc in zip(rows, raw_scales):
                            ri = int(r)
                            if ri in seen_rows:
                                scale_list[seen_rows[ri]] *= sc
                            else:
                                seen_rows[ri] = len(row_list)
                                row_list.append(ri)
                                scale_list.append(sc)

                        row_idx_cpu = torch.tensor(row_list, dtype=torch.long)
                        row_idx_dev = row_idx_cpu.to(device=dev)
                        w_slice = weight[row_idx_dev, :].detach().clone()
                        b_slice = bias[row_idx_dev].detach().clone() if isinstance(bias, torch.Tensor) else None

                        handle.backups.append(
                            _WeightSliceBackup(
                                module_path=module_path,
                                module=proj,
                                axis="rows",
                                indices=row_idx_cpu,
                                weight_backup=w_slice,
                                bias_backup=b_slice,
                            )
                        )
                        handle.num_modified_elements += int(w_slice.numel()) + (
                            int(b_slice.numel()) if b_slice is not None else 0
                        )
                        handle.backup_bytes += int(w_slice.numel() * w_slice.element_size()) + (
                            int(b_slice.numel() * b_slice.element_size()) if b_slice is not None else 0
                        )

                        scale_vec = torch.tensor(scale_list, dtype=torch.float64, device=dev)
                        weight[row_idx_dev, :] = (
                            w_slice.to(dtype=torch.float64) * scale_vec.unsqueeze(1)
                        ).to(dtype=orig_dtype)
                        if isinstance(bias, torch.Tensor) and b_slice is not None:
                            bias[row_idx_dev] = (
                                b_slice.to(dtype=torch.float64) * scale_vec
                            ).to(dtype=bias.dtype)
                        handle.modified_modules.append(module_path)
                    else:
                        # Rank-k projector strictly inside q_nope rows
                        row_idx_cpu = torch.tensor(rows, dtype=torch.long)
                        row_idx_dev = row_idx_cpu.to(device=dev)
                        w_slice = weight[row_idx_dev, :].detach().clone()
                        b_slice = bias[row_idx_dev].detach().clone() if isinstance(bias, torch.Tensor) else None

                        handle.backups.append(
                            _WeightSliceBackup(
                                module_path=module_path,
                                module=proj,
                                axis="rows",
                                indices=row_idx_cpu,
                                weight_backup=w_slice,
                                bias_backup=b_slice,
                            )
                        )
                        handle.num_modified_elements += int(w_slice.numel()) + (
                            int(b_slice.numel()) if b_slice is not None else 0
                        )
                        handle.backup_bytes += int(w_slice.numel() * w_slice.element_size()) + (
                            int(b_slice.numel() * b_slice.element_size()) if b_slice is not None else 0
                        )

                        coeff = 1.0 - float(edit.scale)
                        n_active = len(active_heads)
                        expected_full = n_active * d_nope
                        d_t = edit.direction
                        is_per_head = (
                            (d_t.dim() == 1 and d_t.shape[0] == d_nope)
                            or (
                                d_t.dim() == 2
                                and (d_t.shape[0] == d_nope or d_t.shape[1] == d_nope)
                                and (expected_full != d_nope)
                            )
                        )

                        if is_per_head:
                            u_basis = _orthonormal_basis_columns(d_t, expected_dim=d_nope).to(device=dev)
                            # Reshape w_slice (n_active * d_nope, d_in) -> (n_active, d_nope, d_in)
                            w_f = w_slice.to(dtype=torch.float64).view(n_active, d_nope, -1)
                            proj_term = torch.einsum("dr,rk,hki->hdi", u_basis, u_basis.t(), w_f)
                            w_new = (w_f - coeff * proj_term).reshape(expected_full, -1)
                            weight[row_idx_dev, :] = w_new.to(dtype=orig_dtype)
                            if isinstance(bias, torch.Tensor) and b_slice is not None:
                                b_f = b_slice.to(dtype=torch.float64).view(n_active, d_nope)
                                b_proj = torch.einsum("dr,rk,hk->hd", u_basis, u_basis.t(), b_f)
                                bias[row_idx_dev] = (b_f - coeff * b_proj).reshape(expected_full).to(
                                    dtype=bias.dtype
                                )
                        else:
                            u_basis = _orthonormal_basis_columns(d_t, expected_dim=expected_full).to(
                                device=dev
                            )
                            w_f = w_slice.to(dtype=torch.float64)
                            w_new = w_f - coeff * (u_basis @ (u_basis.t() @ w_f))
                            weight[row_idx_dev, :] = w_new.to(dtype=orig_dtype)
                            if isinstance(bias, torch.Tensor) and b_slice is not None:
                                b_f = b_slice.to(dtype=torch.float64)
                                b_new = b_f - coeff * (u_basis @ (u_basis.t() @ b_f))
                                bias[row_idx_dev] = b_new.to(dtype=bias.dtype)
                        handle.modified_modules.append(module_path)

                elif edit.kind == "residual_subspace_project":
                    assert edit.direction is not None
                    d_out = int(weight.shape[0])
                    u_basis = _orthonormal_basis_columns(edit.direction, expected_dim=d_out).to(device=dev)
                    coeff = 1.0 - float(edit.scale)

                    # Only back up and rewrite rows with non-zero support in U
                    support_mask = u_basis.abs().amax(dim=1) > 0.0
                    support_rows_dev = torch.nonzero(support_mask, as_tuple=False).reshape(-1)

                    if int(support_rows_dev.numel()) == d_out:
                        w_backup = weight.detach().clone()
                        b_backup = bias.detach().clone() if isinstance(bias, torch.Tensor) else None
                        handle.backups.append(
                            _WeightSliceBackup(
                                module_path=module_path,
                                module=proj,
                                axis="full",
                                indices=None,
                                weight_backup=w_backup,
                                bias_backup=b_backup,
                            )
                        )
                        handle.num_modified_elements += int(w_backup.numel()) + (
                            int(b_backup.numel()) if b_backup is not None else 0
                        )
                        handle.backup_bytes += int(w_backup.numel() * w_backup.element_size()) + (
                            int(b_backup.numel() * b_backup.element_size())
                            if b_backup is not None
                            else 0
                        )

                        w_f = w_backup.to(dtype=torch.float64)
                        w_new = w_f - coeff * (u_basis @ (u_basis.t() @ w_f))
                        weight.copy_(w_new.to(dtype=orig_dtype))
                        if isinstance(bias, torch.Tensor) and b_backup is not None:
                            b_f = b_backup.to(dtype=torch.float64)
                            b_new = b_f - coeff * (u_basis @ (u_basis.t() @ b_f))
                            bias.copy_(b_new.to(dtype=bias.dtype))
                    else:
                        support_rows_cpu = support_rows_dev.detach().cpu()
                        w_slice = weight[support_rows_dev, :].detach().clone()
                        b_slice = (
                            bias[support_rows_dev].detach().clone()
                            if isinstance(bias, torch.Tensor)
                            else None
                        )
                        handle.backups.append(
                            _WeightSliceBackup(
                                module_path=module_path,
                                module=proj,
                                axis="rows",
                                indices=support_rows_cpu,
                                weight_backup=w_slice,
                                bias_backup=b_slice,
                            )
                        )
                        handle.num_modified_elements += int(w_slice.numel()) + (
                            int(b_slice.numel()) if b_slice is not None else 0
                        )
                        handle.backup_bytes += int(w_slice.numel() * w_slice.element_size()) + (
                            int(b_slice.numel() * b_slice.element_size()) if b_slice is not None else 0
                        )

                        u_sub = u_basis[support_rows_dev, :]
                        w_f = w_slice.to(dtype=torch.float64)
                        w_new = w_f - coeff * (u_sub @ (u_sub.t() @ w_f))
                        weight[support_rows_dev, :] = w_new.to(dtype=orig_dtype)
                        if isinstance(bias, torch.Tensor) and b_slice is not None:
                            b_f = b_slice.to(dtype=torch.float64)
                            b_new = b_f - coeff * (u_sub @ (u_sub.t() @ b_f))
                            bias[support_rows_dev] = b_new.to(dtype=bias.dtype)

                    handle.modified_modules.append(module_path)

        handle.applied = True
        return handle
    except Exception:
        if handle.backups:
            revert_neuron_surgery(model, handle)
        raise


def revert_neuron_surgery(
    model: nn.Module,
    handle: SurgicalInterventionHandle,
) -> None:
    """
    Restores bit-exact original weights (`max_abs_diff == 0.0`) from `handle` in reverse
    application order. Safe to call multiple times (idempotent after first revert).
    """
    if handle.reverted:
        return

    with torch.no_grad():
        for backup in reversed(handle.backups):
            proj = backup.module
            weight = proj.weight
            bias = getattr(proj, "bias", None)
            dev = weight.device

            if backup.axis == "full":
                weight.copy_(backup.weight_backup.to(device=dev, dtype=weight.dtype))
                if isinstance(bias, torch.Tensor) and backup.bias_backup is not None:
                    bias.copy_(backup.bias_backup.to(device=dev, dtype=bias.dtype))
            elif backup.axis == "cols":
                assert backup.indices is not None
                col_idx = backup.indices.to(device=dev)
                weight[:, col_idx] = backup.weight_backup.to(device=dev, dtype=weight.dtype)
            elif backup.axis == "rows":
                assert backup.indices is not None
                row_idx = backup.indices.to(device=dev)
                weight[row_idx, :] = backup.weight_backup.to(device=dev, dtype=weight.dtype)
                if isinstance(bias, torch.Tensor) and backup.bias_backup is not None:
                    bias[row_idx] = backup.bias_backup.to(device=dev, dtype=bias.dtype)

    handle.backups.clear()
    handle.applied = False
    handle.reverted = True


class SurgicalInterventionContext:
    """Context manager applying a `SurgicalPatchPlan` and guaranteeing bit-exact revert on exit."""

    def __init__(
        self,
        model: nn.Module,
        plan: SurgicalPatchPlan,
        *,
        allow_k_eq_v_mutation: bool = False,
    ):
        self.model = model
        self.plan = plan
        self.allow_k_eq_v_mutation = bool(allow_k_eq_v_mutation)
        self.handle: Optional[SurgicalInterventionHandle] = None

    def __enter__(self) -> SurgicalInterventionHandle:
        self.handle = apply_neuron_surgery(
            self.model,
            self.plan,
            allow_k_eq_v_mutation=self.allow_k_eq_v_mutation,
        )
        return self.handle

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if self.handle is not None and not self.handle.reverted:
            revert_neuron_surgery(self.model, self.handle)
        return False


# ============================================================================
# 5. Delta-Only Serialization (`safetensors` + Embedded JSON Metadata)
# ============================================================================


_PATCH_FORMAT_VERSION = "darksnail-neuron-surgery-patch-v1"
_SENTINEL_KEY = "_darksnail_patch_sentinel"


def save_surgery_patch(
    plan: SurgicalPatchPlan,
    path: Union[str, Path],
) -> Dict[str, Any]:
    """
    Serializes ONLY sparse indices, scales, and small direction tensors from `plan`
    to a `.safetensors` file with embedded JSON metadata (never full model weights!).
    """
    from safetensors.torch import save_file

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tensors: Dict[str, torch.Tensor] = {}
    edit_specs: List[Dict[str, Any]] = []

    for i, edit in enumerate(plan.edits):
        prefix = f"edit.{i}"
        spec: Dict[str, Any] = {
            "layer_idx": int(edit.layer_idx),
            "kind": str(edit.kind),
            "target": edit.target,
            "scale": float(edit.scale),
            "p_rope_ratio": float(edit.p_rope_ratio),
            "prope_layout": str(edit.prope_layout),
            "index_space": str(edit.index_space),
            "description": str(edit.description),
            "has_indices": edit.indices is not None,
            "has_scales": edit.scales is not None,
            "has_direction": edit.direction is not None,
            "has_head_indices": edit.head_indices is not None,
        }

        if edit.indices is not None:
            tensors[f"{prefix}.indices"] = torch.tensor(
                [int(x) for x in edit.indices], dtype=torch.int64, device="cpu"
            ).contiguous()
        if edit.scales is not None:
            tensors[f"{prefix}.scales"] = torch.tensor(
                [float(x) for x in edit.scales], dtype=torch.float32, device="cpu"
            ).contiguous()
        if edit.direction is not None:
            tensors[f"{prefix}.direction"] = (
                edit.direction.detach().to(device="cpu", dtype=torch.float32).contiguous()
            )
        if edit.head_indices is not None:
            tensors[f"{prefix}.head_indices"] = torch.tensor(
                [int(x) for x in edit.head_indices], dtype=torch.int64, device="cpu"
            ).contiguous()

        edit_specs.append(spec)

    if not tensors:
        tensors[_SENTINEL_KEY] = torch.zeros(1, dtype=torch.int8, device="cpu")

    manifest = {
        "format": _PATCH_FORMAT_VERSION,
        "name": str(plan.name),
        "model_id": str(plan.model_id),
        "metadata": plan.metadata,
        "edits": edit_specs,
    }
    st_meta = {
        "format": _PATCH_FORMAT_VERSION,
        "manifest": json.dumps(manifest, separators=(",", ":")),
    }

    save_file(tensors, str(out_path), metadata=st_meta)
    size_bytes = int(os.path.getsize(out_path))
    return {
        "format": _PATCH_FORMAT_VERSION,
        "path": str(out_path),
        "num_edits": len(plan.edits),
        "num_tensors": len(tensors),
        "file_size_bytes": size_bytes,
    }


def load_surgery_patch(path: Union[str, Path]) -> SurgicalPatchPlan:
    """Loads a delta-only `SurgicalPatchPlan` saved by `save_surgery_patch`."""
    from safetensors import safe_open

    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Surgery patch file not found: {in_path}")

    tensors: Dict[str, torch.Tensor] = {}
    with safe_open(str(in_path), framework="pt", device="cpu") as f:
        st_meta = f.metadata() or {}
        for k in f.keys():
            tensors[k] = f.get_tensor(k)

    if "manifest" not in st_meta:
        raise ValueError(
            f"File '{in_path}' is missing DarkSnail neuron surgery manifest metadata."
        )

    manifest = json.loads(st_meta["manifest"])
    fmt = manifest.get("format")
    if fmt != _PATCH_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported surgery patch format {fmt!r} (expected {_PATCH_FORMAT_VERSION!r})."
        )

    edits: List[SurgicalEdit] = []
    for i, spec in enumerate(manifest.get("edits", [])):
        prefix = f"edit.{i}"
        indices = (
            [int(x) for x in tensors[f"{prefix}.indices"].tolist()]
            if spec.get("has_indices")
            else None
        )
        scales = (
            [float(x) for x in tensors[f"{prefix}.scales"].tolist()]
            if spec.get("has_scales")
            else None
        )
        direction = tensors[f"{prefix}.direction"].clone() if spec.get("has_direction") else None
        head_indices = (
            [int(x) for x in tensors[f"{prefix}.head_indices"].tolist()]
            if spec.get("has_head_indices")
            else None
        )

        edits.append(
            SurgicalEdit(
                layer_idx=int(spec["layer_idx"]),
                kind=spec["kind"],
                target=spec.get("target"),
                indices=indices,
                scale=float(spec.get("scale", 0.0)),
                scales=scales,
                direction=direction,
                p_rope_ratio=float(spec.get("p_rope_ratio", 0.25)),
                prope_layout=spec.get("prope_layout", "hf_split_half"),
                index_space=spec.get("index_space", "q_proj_row"),
                head_indices=head_indices,
                description=str(spec.get("description", "")),
            )
        )

    return SurgicalPatchPlan(
        edits=edits,
        name=str(manifest.get("name", "darksnail_neuron_surgery_patch")),
        model_id=str(manifest.get("model_id", "")),
        metadata=dict(manifest.get("metadata", {})),
    )


# ============================================================================
# 6. Convenience Builder from Attribution Reports & Linear Probes
# ============================================================================


def extract_probe_direction(probe_or_tensor: Any) -> torch.Tensor:
    """
    Extracts a raw-residual-space direction tensor from either:
      - A raw `torch.Tensor` (1D `(d,)` or 2D `(k, d)` / `(d, k)`), or
      - A fitted `WagnerAnswerabilityProbe` (accounting for feature standardization
        `w_eff = weight / std` when `probe.std` is present).
    """
    if isinstance(probe_or_tensor, torch.Tensor):
        return probe_or_tensor.detach().cpu().float().clone()

    weight = getattr(probe_or_tensor, "weight", None)
    if isinstance(weight, torch.Tensor):
        w = weight.detach().cpu().float().reshape(-1)
        std = getattr(probe_or_tensor, "std", None)
        if isinstance(std, torch.Tensor):
            s = std.detach().cpu().float().reshape(-1).clamp(min=1e-6)
            if s.numel() == w.numel():
                w = w / s
        return w.clone()

    raise TypeError(
        f"Expected a torch.Tensor or fitted linear probe with `.weight`, got {type(probe_or_tensor).__name__}."
    )


def build_patch_plan_from_reports(
    *,
    mlp_reports: Optional[Mapping[int, NeuronAttributionReport]] = None,
    prope_reports: Optional[Mapping[int, PRoPEChannelReport]] = None,
    probe_directions: Optional[Mapping[int, Any]] = None,
    probe_direction: Optional[Any] = None,
    probe_layer_idx: Optional[int] = None,
    mlp_top_k: int = 16,
    mlp_scale: float = 0.0,
    mlp_selection: SelectionMode = "abs",
    prope_top_k: int = 16,
    prope_scale: float = 0.0,
    probe_target: Literal["self_attn.o_proj", "mlp.down_proj"] = "self_attn.o_proj",
    probe_scale: float = 0.0,
    name: str = "darksnail_neuron_surgery_patch",
    model_id: str = "",
    metadata: Optional[Dict[str, Any]] = None,
    model: Optional[nn.Module] = None,
) -> SurgicalPatchPlan:
    """
    Builds a validated `SurgicalPatchPlan` directly from `NeuronAttributionReport`,
    `PRoPEChannelReport`, and/or `WagnerAnswerabilityProbe` (or direction tensor) inputs.
    """
    plan = SurgicalPatchPlan(
        edits=[],
        name=name,
        model_id=model_id,
        metadata=dict(metadata) if metadata is not None else {},
    )

    if mlp_reports:
        for li in sorted(mlp_reports.keys()):
            rep = mlp_reports[li]
            if mlp_selection == "positive":
                cand = rep.top_positive_indices
            elif mlp_selection == "negative":
                cand = rep.top_negative_indices
            else:
                cand = rep.top_indices
            chosen = list(cand[: max(0, int(mlp_top_k))])
            if chosen:
                plan.add_edit(
                    SurgicalEdit(
                        layer_idx=int(li),
                        kind="mlp_column_dampen",
                        target="mlp.down_proj",
                        indices=chosen,
                        scale=float(mlp_scale),
                        description=(
                            f"Dampen top-{len(chosen)} MLP neurons ({rep.method}, {mlp_selection}) "
                            f"at layer {li} by scale={mlp_scale}"
                        ),
                    )
                )

    if prope_reports:
        for li in sorted(prope_reports.keys()):
            rep = prope_reports[li]
            chosen_rows = list(rep.top_q_nope_row_indices[: max(0, int(prope_top_k))])
            if chosen_rows:
                plan.add_edit(
                    SurgicalEdit(
                        layer_idx=int(li),
                        kind="q_nope_subspace_steer",
                        target="self_attn.q_proj",
                        indices=chosen_rows,
                        scale=float(prope_scale),
                        p_rope_ratio=float(rep.p_rope_ratio),
                        prope_layout=rep.prope_layout,
                        index_space="q_proj_row",
                        description=(
                            f"Steer top-{len(chosen_rows)} q_nope semantic rows "
                            f"(layout={rep.prope_layout}) at layer {li} by scale={prope_scale}"
                        ),
                    )
                )

    merged_probes: Dict[int, Any] = {}
    if probe_directions:
        for li, p_obj in probe_directions.items():
            merged_probes[int(li)] = p_obj
    if probe_direction is not None:
        if probe_layer_idx is None:
            raise ValueError("`probe_layer_idx` must be provided when `probe_direction` is set.")
        merged_probes[int(probe_layer_idx)] = probe_direction

    for li in sorted(merged_probes.keys()):
        direction_t = extract_probe_direction(merged_probes[li])
        plan.add_edit(
            SurgicalEdit(
                layer_idx=int(li),
                kind="residual_subspace_project",
                target=probe_target,
                scale=float(probe_scale),
                direction=direction_t,
                description=(
                    f"Project probe direction out of {probe_target} at layer {li} (alpha={probe_scale})"
                ),
            )
        )

    if model is not None:
        _validate_plan_against_model(model, plan)

    return plan


__all__ = [
    "LayerArchitectureInfo",
    "Gemma4ArchitectureGuard",
    "NeuronAttributionReport",
    "PRoPEChannelReport",
    "NeuronSurgeryLocalizer",
    "SurgicalEdit",
    "SurgicalPatchPlan",
    "SurgicalInterventionHandle",
    "SurgicalInterventionContext",
    "apply_neuron_surgery",
    "revert_neuron_surgery",
    "save_surgery_patch",
    "load_surgery_patch",
    "extract_probe_direction",
    "build_patch_plan_from_reports",
    "prope_subspace_indices",
    "prope_flat_row_indices",
]
