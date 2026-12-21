"""
darksnail.auto_finetune: Automated Manifold-Constrained Fine-Tuning for Project DarkSnail.

Implements a production-grade, VRAM- and Cloud-Run-tmpfs-safe automated fine-tuning stack
tailored for frozen `google/gemma-4-31B-it` (96 GiB RTX PRO 6000 VRAM, 32 GiB tmpfs cap)
and `Meta-Llama-3.1-8B-Instruct`:

  1. Manifold-Constrained `StiefelLoRALinear` & Selective Model Injection:
       y = W_0 x + (alpha / r) B (A x),   A in R^{r x d_in} with A A^T = I_r,   B_0 = 0.
     - Exact Step-0 System-1 homotopy (B = 0 => delta_y == 0.0 identically).
     - `bfloat16`-safe float32 polar/SVD orthogonal retraction onto the row-Stiefel manifold
       via `darksnail.arc3_system2.project_stiefel_orthogonal` so ||A A^T - I_r||_F <= 1e-5.
     - Zero-copy base-layer wrapping compatible with 4-bit `bitsandbytes` (`Linear4bit`),
       reading `in_features`/`out_features` without touching or cloning base weights.
     - Automatically targets Gemma 4 Global layers (`only_global_layers=True`) and skips
       `k_proj` on Global layers where `attention_k_eq_v=True` (`v_proj is None`) when
       `skip_k_eq_v_k_proj=True`.
     - Delta-only `.safetensors` checkpointing (< 150 MB even on Gemma 4 31B) and adapter
       footprint budget enforcement (`estimate_adapter_footprint`).

  2. Riemannian `StiefelLoRAStepManager`:
     - Euclidean AdamW on `lora_B` (and optional co-adapted router parameters).
     - Riemannian tangent-projected landing + exact Stiefel retraction on `lora_A`:
         A_t <- retract(A_t - lr_A * grad_riem - landing_lambda * (A_t A_t^T - I_r) A_t),
         grad_riem = G - sym(G A_t^T) A_t.
     - Gradient clipping, snapshot/rollback support, and exact `max_stiefel_error` telemetry.

  3. Automated Loop 1 — `VerifierGatedAutoTuner`:
     - Integrates directly with `parse_dsl_hypotheses` and `verify_hypothesis_retrodiction`
       from `darksnail.arc3_system2` to reject unparseable, failed-retrodiction, ungrounded,
       or held-out/eval-tagged candidates (strict zero test-set/game-ID leakage guard).
     - Advantage-weighted causal-LM NLL on verified winners + forward-KL anchor to frozen
       Step-0 reference logits computed in-place via `adapters_enabled(model, False)`
       (zero duplicate copy of the 31B base model in VRAM).
     - Automatic non-regression validation gate with snapshot rollback.

  4. Automated Loop 2 — `SparseCoAdaptationTuner`:
     - Co-adapts `StiefelLoRALinear` adapters (and optionally `SurgicalGemma4Attention.router`
       weights when `joint_router=True`) so sparse execution (`surgical_req_depth=r`)
       matches the frozen dense teacher (`surgical_req_depth=0`, adapters disabled) via
       forward-KL logit (or hidden-state) distillation in-place with zero extra VRAM.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import inspect
import json
import math
import os
from pathlib import Path
import re
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from .arc3_system2 import (
    DSLRule,
    ObservedTransition,
    parse_dsl_hypotheses,
    project_stiefel_orthogonal,
    verify_hypothesis_retrodiction,
)
from .gemma4 import GLOBAL_LAYER_INDICES, is_gemma4_global_layer
from .hooks import discover_decoder_layers


# ============================================================================
# Constants & Helpers
# ============================================================================

_DTYPE_MAP: Dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
}

DEFAULT_FORBIDDEN_SPLIT_TOKENS: Tuple[str, ...] = (
    "test",
    "eval",
    "evaluation",
    "heldout",
    "held_out",
    "held-out",
    "benchmark",
    "private",
    "leaderboard",
    "arc3_eval",
    "arc3_test",
)


def _resolve_dtype(dtype: Union[str, torch.dtype]) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    key = str(dtype).strip().lower()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported adapter_dtype '{dtype}'. Expected one of {sorted(_DTYPE_MAP)}.")
    return _DTYPE_MAP[key]


def _get_module_device(module: nn.Module) -> torch.device:
    for p in module.parameters(recurse=True):
        return p.device
    for b in module.buffers(recurse=True):
        return b.device
    return torch.device("cpu")


def _get_linear_dims(module: nn.Module) -> Tuple[int, int]:
    """
    Reads `(in_features, out_features)` safely without indexing quantized weights directly,
    preserving full compatibility with 4-bit `bitsandbytes` (`Linear4bit` / `Params4bit`).
    """
    in_f = getattr(module, "in_features", None)
    out_f = getattr(module, "out_features", None)
    if in_f is not None and out_f is not None:
        return int(in_f), int(out_f)
    weight = getattr(module, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.dim() == 2:
        return int(weight.shape[1]), int(weight.shape[0])
    raise TypeError(
        f"Cannot determine (in_features, out_features) for module of type {type(module).__name__}."
    )


def _is_wrappable_linear(module: nn.Module) -> bool:
    """Returns True for `nn.Linear` or 4-bit/8-bit quantized linear-like modules (not already wrapped)."""
    if isinstance(module, StiefelLoRALinear):
        return False
    if isinstance(module, nn.Linear):
        return True
    has_dims = (
        isinstance(getattr(module, "in_features", None), int)
        and isinstance(getattr(module, "out_features", None), int)
        and hasattr(module, "weight")
    )
    return bool(has_dims)


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits") and isinstance(output.logits, torch.Tensor):
        return output.logits
    if isinstance(output, Mapping) and "logits" in output and isinstance(output["logits"], torch.Tensor):
        return output["logits"]
    if isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Could not extract logits tensor from model output of type {type(output).__name__}.")


def _extract_last_hidden(output: Any) -> Optional[torch.Tensor]:
    if hasattr(output, "hidden_states") and output.hidden_states:
        hs = output.hidden_states
        if isinstance(hs, (tuple, list)) and isinstance(hs[-1], torch.Tensor):
            return hs[-1]
    if isinstance(output, Mapping) and output.get("hidden_states"):
        hs = output["hidden_states"]
        if isinstance(hs, (tuple, list)) and isinstance(hs[-1], torch.Tensor):
            return hs[-1]
    if hasattr(output, "last_hidden_state") and isinstance(output.last_hidden_state, torch.Tensor):
        return output.last_hidden_state
    return None


class _AutogradSafeNanToNumMode(TorchFunctionMode):
    """
    Safely redirects in-place `Tensor.nan_to_num_` on differentiable tensors during autograd
    to out-of-place `torch.nan_to_num`.

    `SurgicalGemma4Attention.forward` calls `F.softmax(scores, ...).nan_to_num_(0.0)`, which
    is safe when `q_proj`/`k_proj` are frozen, but triggers a SoftmaxBackward in-place version
    error when `q_proj` is wrapped in a trainable `StiefelLoRALinear`. Redirecting to
    out-of-place `torch.nan_to_num` preserves identical forward values and exact gradients.
    """

    def __torch_function__(self, func: Any, types: Any, args: Tuple[Any, ...] = (), kwargs: Optional[Dict[str, Any]] = None) -> Any:
        kw = kwargs if kwargs is not None else {}
        if (
            func is torch.Tensor.nan_to_num_
            and torch.is_grad_enabled()
            and len(args) > 0
            and isinstance(args[0], torch.Tensor)
            and args[0].requires_grad
        ):
            return torch.nan_to_num(*args, **kw)
        return func(*args, **kw)


def _forward_model(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    attention_mask: Optional[torch.Tensor] = None,
    output_hidden_states: bool = False,
) -> Any:
    """Invokes `model.forward` cleanly across both HuggingFace CausalLMs and lightweight test models."""
    try:
        sig = inspect.signature(model.forward)
        params = sig.parameters
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        accepts_kwargs = True

    call_kwargs: Dict[str, Any] = {}
    if attention_mask is not None and (accepts_kwargs or "attention_mask" in params):
        call_kwargs["attention_mask"] = attention_mask
    if output_hidden_states and (accepts_kwargs or "output_hidden_states" in params):
        call_kwargs["output_hidden_states"] = True
    if accepts_kwargs or "use_cache" in params:
        call_kwargs["use_cache"] = False

    ctx = _AutogradSafeNanToNumMode() if torch.is_grad_enabled() else nullcontext()
    with ctx:
        return model(input_ids, **call_kwargs)


def _clear_surgical_route_cache(model: nn.Module) -> None:
    cache = getattr(model, "_surgical_route_cache", None)
    if isinstance(cache, dict):
        cache.clear()
    for mod in model.modules():
        if hasattr(mod, "_cached_assignments"):
            mod._cached_assignments = None
        if hasattr(mod, "_cached_block_assignments"):
            mod._cached_block_assignments = None
        if hasattr(mod, "_cached_branch_id"):
            mod._cached_branch_id = None
        if hasattr(mod, "_cached_block_branch_id"):
            mod._cached_block_branch_id = None
        if hasattr(mod, "_cached_branch_r"):
            mod._cached_branch_r = None


# ============================================================================
# 1. Row-Stiefel Retraction & StiefelLoRALinear
# ============================================================================


def retract_row_stiefel(A: torch.Tensor) -> torch.Tensor:
    """
    `bfloat16`-safe float32 polar/SVD retraction onto the row-Stiefel manifold:
      `St_row(r, d_in) = {A in R^{r x d_in} : A A^T = I_r}`.

    Delegates to `darksnail.arc3_system2.project_stiefel_orthogonal` on `A^T` in `float32`
    so `||A A^T - I_r||_F <= 1e-5` (typically ~1e-6 in float32).
    """
    if A.dim() != 2:
        raise ValueError(f"Expected 2D matrix for row-Stiefel retraction, got shape {tuple(A.shape)}.")
    r, d_in = A.shape
    if r > d_in:
        raise ValueError(
            f"Row-Stiefel retraction requires rank r <= d_in, got r={r}, d_in={d_in}."
        )
    orig_dtype = A.dtype
    orig_device = A.device
    A_f = A.detach().to(dtype=torch.float32)
    X_proj = project_stiefel_orthogonal(A_f.t())
    return X_proj.t().contiguous().to(device=orig_device, dtype=orig_dtype)


def row_stiefel_orthogonality_error(A: torch.Tensor) -> float:
    """Computes exact Frobenius Stiefel defect `||A A^T - I_r||_F` in float32."""
    A_f = A.detach().to(dtype=torch.float32)
    r = A_f.shape[0]
    eye = torch.eye(r, device=A_f.device, dtype=torch.float32)
    gram = A_f @ A_f.t()
    return float(torch.linalg.norm(gram - eye, ord="fro").item())


@dataclass
class StiefelLoRAConfig:
    """Configuration for selective Stiefel-LoRA injection on frozen backbones."""

    rank: int = 16
    alpha: float = 16.0
    dropout: float = 0.0
    target_modules: Tuple[str, ...] = ("q_proj", "o_proj")
    only_global_layers: bool = True
    layer_indices: Optional[Sequence[int]] = None
    skip_k_eq_v_k_proj: bool = True
    adapter_dtype: str = "float32"
    seed: int = 20260404

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": int(self.rank),
            "alpha": float(self.alpha),
            "dropout": float(self.dropout),
            "target_modules": list(self.target_modules),
            "only_global_layers": bool(self.only_global_layers),
            "layer_indices": (
                [int(i) for i in self.layer_indices]
                if self.layer_indices is not None
                else None
            ),
            "skip_k_eq_v_k_proj": bool(self.skip_k_eq_v_k_proj),
            "adapter_dtype": str(self.adapter_dtype),
            "seed": int(self.seed),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StiefelLoRAConfig":
        raw_layer_indices = data.get("layer_indices", None)
        parsed_layer_indices = (
            tuple(int(i) for i in raw_layer_indices)
            if raw_layer_indices is not None
            else None
        )
        return cls(
            rank=int(data.get("rank", 16)),
            alpha=float(data.get("alpha", 16.0)),
            dropout=float(data.get("dropout", 0.0)),
            target_modules=tuple(data.get("target_modules", ("q_proj", "o_proj"))),
            only_global_layers=bool(data.get("only_global_layers", True)),
            layer_indices=parsed_layer_indices,
            skip_k_eq_v_k_proj=bool(data.get("skip_k_eq_v_k_proj", True)),
            adapter_dtype=str(data.get("adapter_dtype", "float32")),
            seed=int(data.get("seed", 20260404)),
        )


class StiefelLoRALinear(nn.Module):
    """
    Manifold-constrained LoRA wrapper around any frozen linear layer (including 4-bit
    `bitsandbytes` `Linear4bit` without copying or altering base weights):

        y = W_0 x + (alpha / r) B (A x),
        A in R^{r x d_in} with A A^T = I_r,   B in R^{d_out x r} initialized to 0.

    Guarantees exact Step-0 System-1 homotopy (`B = 0 => delta_y == 0.0` identically).
    """

    def __init__(
        self,
        base_layer: nn.Module,
        rank: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.0,
        adapter_dtype: Union[str, torch.dtype] = "float32",
        seed: int = 20260404,
    ):
        super().__init__()
        if not _is_wrappable_linear(base_layer):
            raise TypeError(
                f"StiefelLoRALinear expects an nn.Linear or quantized linear layer, got {type(base_layer).__name__}."
            )
        if int(rank) <= 0:
            raise ValueError(f"rank must be > 0, got {rank}.")

        self.in_features, self.out_features = _get_linear_dims(base_layer)
        self.rank = min(int(rank), self.in_features)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.dropout_p = float(dropout)
        self.enabled: bool = True

        # Freeze base layer strictly in-place without cloning weights
        for p in base_layer.parameters(recurse=True):
            if p.requires_grad:
                p.requires_grad_(False)
        self.base_layer = base_layer

        param_dtype = _resolve_dtype(adapter_dtype)
        dev = _get_module_device(base_layer)

        self.lora_dropout: nn.Module = (
            nn.Dropout(p=self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()
        )

        # Deterministic row-Stiefel initialization of A (A A^T = I_r) and exact-zero B
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        raw_A = torch.randn((self.rank, self.in_features), generator=gen, dtype=torch.float32)
        orth_A = retract_row_stiefel(raw_A).to(device=dev, dtype=param_dtype)
        self.lora_A = nn.Parameter(orth_A)
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), device=dev, dtype=param_dtype))

    @property
    def weight(self) -> Optional[torch.Tensor]:
        return getattr(self.base_layer, "weight", None)

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return getattr(self.base_layer, "bias", None)

    @torch.no_grad()
    def retract_stiefel_(self) -> float:
        """Retracts `lora_A` onto `{A : A A^T = I_r}` in float32 and returns Frobenius defect."""
        proj = retract_row_stiefel(self.lora_A.data)
        self.lora_A.data.copy_(proj)
        return self.stiefel_orthogonality_error()

    def stiefel_orthogonality_error(self) -> float:
        """Returns Frobenius orthogonality defect `||A A^T - I_r||_F`."""
        return row_stiefel_orthogonality_error(self.lora_A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if not self.enabled:
            return base_out

        # Compute adapter path in adapter dtype (default float32, bfloat16-safe)
        x_in = self.lora_dropout(x)
        x_a = x_in.to(device=self.lora_A.device, dtype=self.lora_A.dtype)
        h = F.linear(x_a, self.lora_A)
        delta = F.linear(h, self.lora_B) * self.scaling
        return base_out + delta.to(device=base_out.device, dtype=base_out.dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, scaling={self.scaling:.4f}, "
            f"enabled={self.enabled}"
        )


# ============================================================================
# 2. Selective Model Injection, Removal, Context Managers & Checkpointing
# ============================================================================


def _is_heterogeneous_gemma4_model(model: nn.Module, layers: Sequence[nn.Module]) -> bool:
    total_layers = len(layers)
    if total_layers == 60:
        return True
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    if text_cfg is not None:
        mtype = str(getattr(text_cfg, "model_type", "")).lower()
        if "gemma4" in mtype:
            return True
        if getattr(text_cfg, "layer_types", None) is not None:
            return True
    for lyr in layers:
        attn = getattr(lyr, "self_attn", None)
        if attn is not None and (hasattr(attn, "is_sliding") or hasattr(attn, "layer_type")):
            return True
        if hasattr(lyr, "attention_type"):
            return True
    return False


def _is_k_eq_v_attention(attn: nn.Module, is_global: bool, model_config: Any = None) -> bool:
    """Detects Gemma 4 unified K=V Global attention (`attention_k_eq_v=True`, `v_proj is None`)."""
    if bool(getattr(attn, "k_eq_v", False)):
        return True
    if getattr(attn, "v_proj", None) is None and hasattr(attn, "k_proj"):
        return True
    if is_global and model_config is not None:
        text_cfg = getattr(model_config, "text_config", model_config)
        if bool(getattr(text_cfg, "attention_k_eq_v", False)):
            return True
    return False


def iter_stiefel_lora_modules(model: nn.Module) -> Iterator[Tuple[str, StiefelLoRALinear]]:
    """Yields `(qualified_name, StiefelLoRALinear)` for every injected adapter in `model`."""
    for name, module in model.named_modules():
        if isinstance(module, StiefelLoRALinear):
            yield name, module


def inject_stiefel_lora(
    model: nn.Module,
    config: Optional[StiefelLoRAConfig] = None,
) -> nn.Module:
    """
    Freezes all base model parameters and wraps matched linear projections in `StiefelLoRALinear`.

    - On heterogeneous Gemma 4 models (`only_global_layers=True`), wraps ONLY Global layers
      and leaves Local sliding-window layers untouched.
    - On homogeneous models (e.g. Llama-3.1-8B), all decoder layers are full-attention layers
      and are eligible.
    - When `skip_k_eq_v_k_proj=True`, automatically skips `k_proj` on Global attention modules
      where `attention_k_eq_v=True` (`v_proj is None`).
    """
    cfg = config if config is not None else StiefelLoRAConfig()
    target_set = set(cfg.target_modules)

    # Freeze every existing base parameter without touching quantized non-float tensors
    for p in model.parameters():
        if p.requires_grad:
            p.requires_grad_(False)

    injected_names: List[str] = []
    skipped_modules: List[Tuple[str, str]] = []
    model_cfg = getattr(model, "config", None)
    seed_counter = 0

    try:
        layers = discover_decoder_layers(model)
    except AttributeError:
        layers = None

    if layers is not None:
        total_layers = len(layers)
        heterogeneous = _is_heterogeneous_gemma4_model(model, layers)
        allowed_layer_indices: Optional[set] = (
            {int(i) for i in cfg.layer_indices}
            if cfg.layer_indices is not None
            else None
        )

        for layer_idx, layer in enumerate(layers):
            if allowed_layer_indices is not None and layer_idx not in allowed_layer_indices:
                continue
            is_global = (
                is_gemma4_global_layer(layer, layer_idx, total_layers=total_layers)
                if heterogeneous
                else True
            )
            if cfg.only_global_layers and heterogeneous and not is_global:
                continue

            attn = getattr(layer, "self_attn", None)
            k_eq_v = (
                _is_k_eq_v_attention(attn, is_global=is_global, model_config=model_cfg)
                if attn is not None
                else False
            )

            # Traverse submodules inside this decoder layer without descending into already wrapped adapters
            stack: List[Tuple[str, nn.Module]] = [(f"layers.{layer_idx}", layer)]
            while stack:
                prefix, parent = stack.pop(0)
                if isinstance(parent, StiefelLoRALinear):
                    continue
                for child_name, child in list(parent.named_children()):
                    full_name = f"{prefix}.{child_name}"
                    if isinstance(child, StiefelLoRALinear):
                        continue
                    if child_name in target_set and _is_wrappable_linear(child):
                        if (
                            cfg.skip_k_eq_v_k_proj
                            and child_name == "k_proj"
                            and parent is attn
                            and k_eq_v
                        ):
                            skipped_modules.append((full_name, "attention_k_eq_v"))
                            continue
                        wrapped = StiefelLoRALinear(
                            child,
                            rank=cfg.rank,
                            alpha=cfg.alpha,
                            dropout=cfg.dropout,
                            adapter_dtype=cfg.adapter_dtype,
                            seed=int(cfg.seed) + seed_counter,
                        )
                        setattr(parent, child_name, wrapped)
                        injected_names.append(full_name)
                        seed_counter += 1
                    else:
                        stack.append((full_name, child))
    else:
        # Generic fallback for flat models without a decoder `.layers` ModuleList
        stack_flat: List[Tuple[str, nn.Module]] = [("", model)]
        while stack_flat:
            prefix, parent = stack_flat.pop(0)
            if isinstance(parent, StiefelLoRALinear):
                continue
            for child_name, child in list(parent.named_children()):
                full_name = f"{prefix}.{child_name}" if prefix else child_name
                if isinstance(child, StiefelLoRALinear):
                    continue
                if child_name in target_set and _is_wrappable_linear(child):
                    wrapped = StiefelLoRALinear(
                        child,
                        rank=cfg.rank,
                        alpha=cfg.alpha,
                        dropout=cfg.dropout,
                        adapter_dtype=cfg.adapter_dtype,
                        seed=int(cfg.seed) + seed_counter,
                    )
                    setattr(parent, child_name, wrapped)
                    injected_names.append(full_name)
                    seed_counter += 1
                else:
                    stack_flat.append((full_name, child))

    model._stiefel_lora_config = cfg
    model._stiefel_lora_injected_modules = injected_names
    model._stiefel_lora_skipped_modules = skipped_modules
    return model


def remove_stiefel_lora(model: nn.Module) -> nn.Module:
    """Unwraps all `StiefelLoRALinear` modules in-place, restoring original base layers untouched."""
    replacements: List[Tuple[nn.Module, str, nn.Module]] = []
    for parent in model.modules():
        for child_name, child in parent.named_children():
            if isinstance(child, StiefelLoRALinear):
                replacements.append((parent, child_name, child.base_layer))
    for parent, child_name, base_layer in replacements:
        setattr(parent, child_name, base_layer)
    if hasattr(model, "_stiefel_lora_injected_modules"):
        model._stiefel_lora_injected_modules = []
    return model


def get_stiefel_lora_report(model: nn.Module) -> Dict[str, Any]:
    """Returns structured diagnostics for all injected `StiefelLoRALinear` adapters."""
    modules = list(iter_stiefel_lora_modules(model))
    errors = [m.stiefel_orthogonality_error() for _, m in modules]
    return {
        "num_adapter_modules": len(modules),
        "module_names": [name for name, _ in modules],
        "skipped_modules": list(getattr(model, "_stiefel_lora_skipped_modules", [])),
        "max_stiefel_error": max(errors) if errors else 0.0,
        "mean_stiefel_error": (sum(errors) / len(errors)) if errors else 0.0,
        "enabled_count": sum(1 for _, m in modules if m.enabled),
    }


@contextmanager
def adapters_enabled(model: nn.Module, enabled: bool = True) -> Iterator[None]:
    """
    Context manager toggling all `StiefelLoRALinear` adapters in `model` in-place.

    Allows computing frozen Step-0 dense reference logits (`adapters_enabled(model, False)`)
    with ZERO extra copy of the 31B base model in VRAM.
    """
    saved: List[Tuple[StiefelLoRALinear, bool]] = []
    flag = bool(enabled)
    for _, mod in iter_stiefel_lora_modules(model):
        saved.append((mod, mod.enabled))
        mod.enabled = flag
    try:
        yield
    finally:
        for mod, prev in saved:
            mod.enabled = prev


@contextmanager
def surgical_depth_override(model: nn.Module, req_depth: Optional[int]) -> Iterator[None]:
    """
    Context manager temporarily setting `surgical_req_depth` across `model.config`,
    `model.config.text_config`, and all attention submodules with `.config` or
    `.surgical_req_depth` attributes, clearing cached routing states cleanly on switch.
    """
    cfg_objs: List[Any] = []
    seen_ids: set = set()

    def _add_cfg(obj: Any) -> None:
        if obj is not None and id(obj) not in seen_ids:
            seen_ids.add(id(obj))
            cfg_objs.append(obj)

    root_cfg = getattr(model, "config", None)
    _add_cfg(root_cfg)
    if root_cfg is not None:
        _add_cfg(getattr(root_cfg, "text_config", None))

    attr_mods: List[Tuple[nn.Module, bool, Any]] = []
    for mod in model.modules():
        _add_cfg(getattr(mod, "config", None))
        _add_cfg(getattr(mod, "root_config", None))
        if hasattr(mod, "surgical_req_depth"):
            attr_mods.append((mod, True, getattr(mod, "surgical_req_depth")))

    saved_cfgs: List[Tuple[Any, bool, Any]] = []
    for cfg in cfg_objs:
        had_attr = hasattr(cfg, "surgical_req_depth")
        prev_val = getattr(cfg, "surgical_req_depth", None)
        saved_cfgs.append((cfg, had_attr, prev_val))
        setattr(cfg, "surgical_req_depth", req_depth)

    for mod, _, _ in attr_mods:
        setattr(mod, "surgical_req_depth", req_depth)

    _clear_surgical_route_cache(model)
    try:
        yield
    finally:
        for cfg, had_attr, prev_val in saved_cfgs:
            if had_attr:
                setattr(cfg, "surgical_req_depth", prev_val)
            else:
                try:
                    delattr(cfg, "surgical_req_depth")
                except AttributeError:
                    setattr(cfg, "surgical_req_depth", None)
        for mod, _, prev_val in attr_mods:
            setattr(mod, "surgical_req_depth", prev_val)
        _clear_surgical_route_cache(model)


def extract_stiefel_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """
    Extracts ONLY `lora_A` and `lora_B` tensors from all `StiefelLoRALinear` modules in `model`
    as contiguous CPU tensors. Never includes frozen base model weights.
    """
    tensors: Dict[str, torch.Tensor] = {}
    for name, mod in iter_stiefel_lora_modules(model):
        tensors[f"{name}.lora_A"] = mod.lora_A.detach().contiguous().cpu()
        tensors[f"{name}.lora_B"] = mod.lora_B.detach().contiguous().cpu()
    return tensors


def estimate_adapter_footprint(
    model: nn.Module,
    max_adapter_bytes: int = 512 * 1024 * 1024,
    *,
    enforce_limit: bool = True,
) -> Dict[str, Any]:
    """
    Reports trainable parameters, total parameters, trainable ratio, and delta-only `.safetensors`
    footprint in bytes/MB. Asserts `adapter_bytes <= max_adapter_bytes` (Cloud Run 32 GiB tmpfs
    safety guard) when `enforce_limit=True`.
    """
    total_params = sum(int(p.numel()) for p in model.parameters())
    trainable_params = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)

    adapter_modules = list(iter_stiefel_lora_modules(model))
    adapter_params = 0
    adapter_bytes = 0
    for _, mod in adapter_modules:
        for t in (mod.lora_A, mod.lora_B):
            adapter_params += int(t.numel())
            adapter_bytes += int(t.numel() * t.element_size())

    # Include conservative safetensors JSON header overhead estimate (~128 bytes per tensor)
    estimated_safetensors_bytes = adapter_bytes + (2 * len(adapter_modules) * 128 + 256 if adapter_modules else 0)
    within_budget = estimated_safetensors_bytes <= int(max_adapter_bytes)

    report: Dict[str, Any] = {
        "num_adapter_modules": len(adapter_modules),
        "adapter_params": adapter_params,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_ratio": float(trainable_params) / float(max(1, total_params)),
        "adapter_bytes": adapter_bytes,
        "estimated_safetensors_bytes": estimated_safetensors_bytes,
        "adapter_mb": float(adapter_bytes) / (1024.0 * 1024.0),
        "estimated_safetensors_mb": float(estimated_safetensors_bytes) / (1024.0 * 1024.0),
        "max_adapter_bytes": int(max_adapter_bytes),
        "within_budget": within_budget,
    }
    if enforce_limit and not within_budget:
        raise ValueError(
            f"Stiefel-LoRA adapter footprint ({estimated_safetensors_bytes} bytes = "
            f"{report['estimated_safetensors_mb']:.2f} MB) exceeds max_adapter_bytes "
            f"({int(max_adapter_bytes)} bytes)."
        )
    return report


def save_stiefel_lora_adapter(
    model: nn.Module,
    path: Union[str, Path],
    config: Optional[StiefelLoRAConfig] = None,
    *,
    extra_metadata: Optional[Mapping[str, Any]] = None,
    max_adapter_bytes: int = 512 * 1024 * 1024,
) -> Dict[str, Any]:
    """
    Saves ONLY `lora_A` / `lora_B` adapter weights + JSON metadata to a `.safetensors` file.
    Strictly never serializes frozen base weights (Cloud Run 32 GiB `tmpfs`-safe).
    """
    footprint = estimate_adapter_footprint(model, max_adapter_bytes=max_adapter_bytes, enforce_limit=True)
    tensors = extract_stiefel_lora_state_dict(model)
    if not tensors:
        raise ValueError("No StiefelLoRALinear modules found on model; nothing to save.")

    cfg = config if config is not None else getattr(model, "_stiefel_lora_config", None)
    module_names = sorted({k.rsplit(".", 1)[0] for k in tensors})

    meta: Dict[str, str] = {
        "format": "darksnail-stiefel-lora-v1",
        "num_modules": str(len(module_names)),
        "module_names": json.dumps(module_names),
        "adapter_params": str(footprint["adapter_params"]),
        "adapter_bytes": str(footprint["adapter_bytes"]),
    }
    if cfg is not None:
        meta["config"] = json.dumps(cfg.to_dict())
    if extra_metadata:
        for k, v in extra_metadata.items():
            meta[f"extra.{k}"] = v if isinstance(v, str) else json.dumps(v)

    path_str = str(path)
    parent_dir = os.path.dirname(os.path.abspath(path_str))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    try:
        from safetensors.torch import save_file

        save_file(tensors, path_str, metadata=meta)
        backend = "safetensors"
    except Exception:
        torch.save({"tensors": tensors, "metadata": meta}, path_str)
        backend = "torch"

    file_bytes = os.path.getsize(path_str)
    if file_bytes > int(max_adapter_bytes):
        raise ValueError(
            f"Saved adapter file ({file_bytes} bytes) exceeded max_adapter_bytes ({max_adapter_bytes})."
        )

    return {
        "path": path_str,
        "backend": backend,
        "num_modules": len(module_names),
        "num_tensors": len(tensors),
        "file_bytes": file_bytes,
        "file_mb": float(file_bytes) / (1024.0 * 1024.0),
        "metadata": meta,
    }


def load_stiefel_lora_adapter(
    model: nn.Module,
    path: Union[str, Path],
    *,
    strict: bool = True,
    retract_after_load: bool = False,
) -> Dict[str, Any]:
    """
    Loads delta-only `lora_A` / `lora_B` tensors from a `.safetensors` checkpoint into an
    already-injected `model`. Preserves exact bit-for-bit round-trip fidelity when
    `retract_after_load=False`.
    """
    path_str = str(path)
    metadata: Dict[str, str] = {}
    try:
        from safetensors import safe_open
        from safetensors.torch import load_file

        with safe_open(path_str, framework="pt", device="cpu") as f:
            metadata = dict(f.metadata() or {})
        tensors = load_file(path_str, device="cpu")
    except Exception:
        ckpt = torch.load(path_str, map_location="cpu", weights_only=False)
        tensors = ckpt.get("tensors", ckpt)
        metadata = dict(ckpt.get("metadata", {}))

    mod_map = dict(iter_stiefel_lora_modules(model))
    expected_keys = {f"{name}.{suffix}" for name in mod_map for suffix in ("lora_A", "lora_B")}
    loaded_keys: set = set()
    unexpected_keys: List[str] = []

    with torch.no_grad():
        for key, tensor in tensors.items():
            if "." not in key:
                unexpected_keys.append(key)
                continue
            mod_name, param_name = key.rsplit(".", 1)
            if mod_name not in mod_map or param_name not in ("lora_A", "lora_B"):
                unexpected_keys.append(key)
                continue
            mod = mod_map[mod_name]
            target_param = getattr(mod, param_name)
            if tuple(target_param.shape) != tuple(tensor.shape):
                raise ValueError(
                    f"Shape mismatch for '{key}': checkpoint has {tuple(tensor.shape)}, "
                    f"model expects {tuple(target_param.shape)}."
                )
            target_param.data.copy_(tensor.to(device=target_param.device, dtype=target_param.dtype))
            loaded_keys.add(key)

        if retract_after_load:
            for mod in mod_map.values():
                mod.retract_stiefel_()

    missing_keys = sorted(expected_keys - loaded_keys)
    if strict and (missing_keys or unexpected_keys):
        raise KeyError(
            f"Strict Stiefel-LoRA load failed: missing={missing_keys}, unexpected={unexpected_keys}."
        )

    return {
        "path": path_str,
        "loaded_tensors": len(loaded_keys),
        "loaded_modules": len({k.rsplit(".", 1)[0] for k in loaded_keys}),
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "metadata": metadata,
    }


# ============================================================================
# 3. Riemannian Stiefel-LoRA Optimizer Helper (StiefelLoRAStepManager)
# ============================================================================


_LAYER_INDEX_RE = re.compile(r"layers\.(\d+)\.")


def _infer_total_decoder_layers(model: nn.Module, observed_indices: Sequence[int]) -> int:
    try:
        layers = discover_decoder_layers(model)
        if layers is not None and len(layers) > 0:
            return len(layers)
    except AttributeError:
        pass
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    n_cfg = getattr(text_cfg, "num_hidden_layers", None) if text_cfg is not None else None
    if isinstance(n_cfg, int) and n_cfg > 0:
        return n_cfg
    return (max(observed_indices) + 1) if observed_indices else 0


class StiefelLoRAStepManager:
    """
    Riemannian optimization manager for `StiefelLoRALinear` adapters:
      - Euclidean AdamW updates on `lora_B` (and optional extra Euclidean parameters such as
        `SurgicalGemma4Attention.router` weights).
      - Riemannian tangent-projected landing + exact row-Stiefel retraction on `lora_A`:
            grad_riem = G - sym(G A_t^T) A_t
            A_{t+1} = retract(A_t - lr_A * grad_riem - landing_lambda * (A_t A_t^T - I_r) A_t)
      - Optional independent per-layer gradient clipping before global gradient norm clipping,
        optional cosine LR schedule across Euclidean + Riemannian learning rates, snapshot/rollback
        support, and exact `max_stiefel_error` telemetry after every step.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 1e-3,
        lr_a: Optional[float] = None,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        landing_lambda: float = 1.0 / 3.0,
        max_grad_norm: float = 1.0,
        per_layer_max_grad_norm: Optional[float] = None,
        cosine_total_steps: Optional[int] = None,
        min_lr_ratio: float = 0.1,
        extra_euclidean_params: Optional[Sequence[nn.Parameter]] = None,
        extra_lr: Optional[float] = None,
    ):
        self.model = model
        self.lr = float(lr)
        self.lr_a = float(lr if lr_a is None else lr_a)
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.landing_lambda = float(landing_lambda)
        self.max_grad_norm = float(max_grad_norm)
        self.per_layer_max_grad_norm: Optional[float] = (
            None if per_layer_max_grad_norm is None else float(per_layer_max_grad_norm)
        )
        self.cosine_total_steps: Optional[int] = (
            None if cosine_total_steps is None else int(cosine_total_steps)
        )
        self.min_lr_ratio = float(min_lr_ratio)
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be in [0.0, 1.0], got {min_lr_ratio}.")
        self.step_count: int = 0

        self.adapter_modules: List[Tuple[str, StiefelLoRALinear]] = list(
            iter_stiefel_lora_modules(model)
        )
        if not self.adapter_modules:
            raise ValueError(
                "No StiefelLoRALinear modules found in model. Call inject_stiefel_lora(model, ...) first."
            )

        self.a_params: List[nn.Parameter] = [m.lora_A for _, m in self.adapter_modules]
        self.b_params: List[nn.Parameter] = [m.lora_B for _, m in self.adapter_modules]

        # Deduplicate extra Euclidean parameters (e.g. router weights)
        seen_ids = {id(p) for p in self.a_params} | {id(p) for p in self.b_params}
        self.extra_params: List[nn.Parameter] = []
        if extra_euclidean_params:
            for p in extra_euclidean_params:
                if id(p) not in seen_ids:
                    seen_ids.add(id(p))
                    self.extra_params.append(p)

        param_groups: List[Dict[str, Any]] = [
            {
                "params": self.b_params,
                "lr": self.lr,
                "betas": self.betas,
                "eps": self.eps,
                "weight_decay": self.weight_decay,
            }
        ]
        if self.extra_params:
            param_groups.append(
                {
                    "params": self.extra_params,
                    "lr": float(self.lr if extra_lr is None else extra_lr),
                    "betas": self.betas,
                    "eps": self.eps,
                    "weight_decay": self.weight_decay,
                }
            )
        self.euclidean_optimizer = torch.optim.AdamW(param_groups)
        self._base_group_lrs: List[float] = [
            float(g["lr"]) for g in self.euclidean_optimizer.param_groups
        ]

    def _cosine_lr_multiplier(self, step: Optional[int] = None) -> float:
        """Computes cosine decay multiplier in `[min_lr_ratio, 1.0]` for `step_count`."""
        if self.cosine_total_steps is None or self.cosine_total_steps <= 0:
            return 1.0
        s = self.step_count if step is None else int(step)
        t_total = float(self.cosine_total_steps)
        progress = min(max(float(s), 0.0), t_total) / t_total
        return self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (
            1.0 + math.cos(math.pi * progress)
        )

    def all_trainable_params(self) -> List[nn.Parameter]:
        return self.a_params + self.b_params + self.extra_params

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.euclidean_optimizer.zero_grad(set_to_none=set_to_none)
        for p in self.a_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def max_stiefel_error(self) -> float:
        if not self.adapter_modules:
            return 0.0
        return max(m.stiefel_orthogonality_error() for _, m in self.adapter_modules)

    def mean_stiefel_error(self) -> float:
        if not self.adapter_modules:
            return 0.0
        errs = [m.stiefel_orthogonality_error() for _, m in self.adapter_modules]
        return sum(errs) / float(len(errs))

    @torch.no_grad()
    def collect_layer_grad_norms(self) -> Dict[str, float]:
        """
        Inspects `.grad` on all managed `StiefelLoRALinear` adapter parameters grouped by
        decoder layer index (via `layers\\.(\\d+)\\.` or module-name fallback), returning
        per-layer L2 gradient norms (`layer_<idx>`) plus lower-third vs upper-two-thirds
        summary ratios (`lower_third_mean`, `upper_two_thirds_mean`, `lower_to_upper_ratio`)
        when managed layers span multiple thirds (Gemma 4 backward diagnostic, arXiv:2611.27243v1).
        """
        indexed_sq: Dict[int, float] = {}
        fallback_sq: Dict[str, float] = {}

        for name, mod in self.adapter_modules:
            mod_sq = 0.0
            has_grad = False
            for p in (mod.lora_A, mod.lora_B):
                if p.grad is not None:
                    has_grad = True
                    mod_sq += float(p.grad.detach().float().pow(2).sum().item())
            if not has_grad:
                continue

            match = _LAYER_INDEX_RE.search(name)
            if match is not None:
                lidx = int(match.group(1))
                indexed_sq[lidx] = indexed_sq.get(lidx, 0.0) + mod_sq
            else:
                fallback_sq[name] = fallback_sq.get(name, 0.0) + mod_sq

        norms: Dict[str, float] = {}
        for lidx in sorted(indexed_sq):
            norms[f"layer_{lidx}"] = math.sqrt(max(0.0, indexed_sq[lidx]))
        for mod_name in sorted(fallback_sq):
            norms[mod_name] = math.sqrt(max(0.0, fallback_sq[mod_name]))

        if len(indexed_sq) >= 2:
            obs_indices = sorted(indexed_sq)
            total_layers = _infer_total_decoder_layers(self.model, obs_indices)
            if total_layers > 0:
                lower_cutoff = float(total_layers) / 3.0
                lower_vals = [
                    norms[f"layer_{idx}"] for idx in obs_indices if float(idx) < lower_cutoff
                ]
                upper_vals = [
                    norms[f"layer_{idx}"] for idx in obs_indices if float(idx) >= lower_cutoff
                ]
                if lower_vals and upper_vals:
                    lower_mean = sum(lower_vals) / float(len(lower_vals))
                    upper_mean = sum(upper_vals) / float(len(upper_vals))
                    norms["lower_third_mean"] = lower_mean
                    norms["upper_two_thirds_mean"] = upper_mean
                    norms["lower_to_upper_ratio"] = (
                        lower_mean / max(upper_mean, 1e-12) if lower_mean > 0.0 else 0.0
                    )

        return norms

    @torch.no_grad()
    def snapshot_state(self) -> Dict[str, Any]:
        """Captures an in-memory snapshot of all trainable adapter/router weights and optimizer state."""
        weights: Dict[str, torch.Tensor] = {}
        for name, mod in self.adapter_modules:
            weights[f"{name}.lora_A"] = mod.lora_A.detach().clone()
            weights[f"{name}.lora_B"] = mod.lora_B.detach().clone()
        extra_weights = [p.detach().clone() for p in self.extra_params]
        raw_sd = self.euclidean_optimizer.state_dict()
        opt_state = {
            "state": {
                k: {
                    sk: (sv.clone() if isinstance(sv, torch.Tensor) else sv)
                    for sk, sv in v.items()
                }
                for k, v in raw_sd["state"].items()
            },
            "param_groups": [
                {gk: (list(gv) if isinstance(gv, list) else gv) for gk, gv in g.items()}
                for g in raw_sd["param_groups"]
            ],
        }
        return {
            "weights": weights,
            "extra_weights": extra_weights,
            "opt_state": opt_state,
            "group_lrs": [float(g["lr"]) for g in self.euclidean_optimizer.param_groups],
            "step_count": int(self.step_count),
        }

    @torch.no_grad()
    def restore_state(self, snapshot: Mapping[str, Any]) -> None:
        """Restores adapter/router weights and optimizer state from a previous `snapshot_state()`."""
        weights = snapshot["weights"]
        for name, mod in self.adapter_modules:
            mod.lora_A.data.copy_(weights[f"{name}.lora_A"].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.data.copy_(weights[f"{name}.lora_B"].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
        for p, saved in zip(self.extra_params, snapshot.get("extra_weights", [])):
            p.data.copy_(saved.to(device=p.device, dtype=p.dtype))
        if "opt_state" in snapshot:
            raw_opt = snapshot["opt_state"]
            opt_copy = {
                "state": {
                    k: {
                        sk: (sv.clone() if isinstance(sv, torch.Tensor) else sv)
                        for sk, sv in v.items()
                    }
                    for k, v in raw_opt["state"].items()
                },
                "param_groups": [
                    {gk: (list(gv) if isinstance(gv, list) else gv) for gk, gv in g.items()}
                    for g in raw_opt["param_groups"]
                ],
            }
            self.euclidean_optimizer.load_state_dict(opt_copy)
        if "group_lrs" in snapshot:
            for g, saved_lr in zip(self.euclidean_optimizer.param_groups, snapshot["group_lrs"]):
                g["lr"] = float(saved_lr)
        self.step_count = int(snapshot.get("step_count", self.step_count))

    @torch.no_grad()
    def step(self) -> Dict[str, Any]:
        """
        Executes one combined optimization step:
          1. Captures raw pre-clip per-layer adapter gradient norms (`collect_layer_grad_norms`).
          2. Optionally clips gradients independently per decoder layer (`per_layer_max_grad_norm`)
             and separately on `extra_params`, BEFORE the optional global gradient clip.
          3. Optionally applies cosine LR scaling to Euclidean param groups and `lr_a`.
          4. Steps Euclidean AdamW on `lora_B` (and extra params).
          5. Steps Riemannian tangent-projected landing + exact row-Stiefel retraction on `lora_A`.
        """
        layer_grad_norms = self.collect_layer_grad_norms()

        if self.per_layer_max_grad_norm is not None and self.per_layer_max_grad_norm > 0.0:
            per_layer_groups: Dict[Any, List[nn.Parameter]] = {}
            for name, mod in self.adapter_modules:
                match = _LAYER_INDEX_RE.search(name)
                key: Any = int(match.group(1)) if match is not None else name
                grp = per_layer_groups.setdefault(key, [])
                if mod.lora_A.grad is not None:
                    grp.append(mod.lora_A)
                if mod.lora_B.grad is not None:
                    grp.append(mod.lora_B)
            for grp_params in per_layer_groups.values():
                if grp_params:
                    torch.nn.utils.clip_grad_norm_(
                        grp_params, max_norm=self.per_layer_max_grad_norm
                    )
            extra_with_grad = [p for p in self.extra_params if p.grad is not None]
            if extra_with_grad:
                torch.nn.utils.clip_grad_norm_(
                    extra_with_grad, max_norm=self.per_layer_max_grad_norm
                )

        params_with_grad = [p for p in self.all_trainable_params() if p.grad is not None]
        if params_with_grad:
            if self.max_grad_norm > 0.0:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(params_with_grad, max_norm=self.max_grad_norm).item()
                )
            else:
                grad_norm = float(
                    math.sqrt(
                        sum(float(p.grad.detach().float().pow(2).sum().item()) for p in params_with_grad)
                    )
                )
        else:
            grad_norm = 0.0

        lr_mult = self._cosine_lr_multiplier()
        if self.cosine_total_steps is not None and self.cosine_total_steps > 0:
            for group, base_lr in zip(self.euclidean_optimizer.param_groups, self._base_group_lrs):
                group["lr"] = base_lr * lr_mult
            eff_lr_a = self.lr_a * lr_mult
        else:
            eff_lr_a = self.lr_a

        num_b_updated = sum(1 for p in self.b_params if p.grad is not None)
        num_extra_updated = sum(1 for p in self.extra_params if p.grad is not None)

        # 1. Euclidean AdamW update on lora_B (+ optional extra params)
        self.euclidean_optimizer.step()

        # 2. Riemannian tangent-projected landing + Stiefel retraction on lora_A
        num_a_updated = 0
        stiefel_errors: List[float] = []
        for _, mod in self.adapter_modules:
            A_param = mod.lora_A
            if A_param.grad is not None:
                A_f = A_param.data.to(dtype=torch.float32)
                G_f = A_param.grad.detach().to(device=A_f.device, dtype=torch.float32)
                r = A_f.shape[0]
                eye = torch.eye(r, device=A_f.device, dtype=torch.float32)

                # Row-Stiefel tangent projection: grad_riem = G - sym(G A^T) A
                ga_t = G_f @ A_f.t()
                sym_ga_t = 0.5 * (ga_t + ga_t.t())
                grad_riem = G_f - sym_ga_t @ A_f

                # Landing normal term: lambda * (A A^T - I_r) A
                defect = (A_f @ A_f.t()) - eye
                landing = self.landing_lambda * (defect @ A_f)

                A_cand = A_f - eff_lr_a * grad_riem - landing
                A_retracted = retract_row_stiefel(A_cand)
                A_param.data.copy_(A_retracted.to(device=A_param.device, dtype=A_param.dtype))
                num_a_updated += 1
            stiefel_errors.append(mod.stiefel_orthogonality_error())

        self.step_count += 1
        max_err = max(stiefel_errors) if stiefel_errors else 0.0
        mean_err = (sum(stiefel_errors) / float(len(stiefel_errors))) if stiefel_errors else 0.0
        return {
            "step": float(self.step_count),
            "grad_norm": grad_norm,
            "lr_multiplier": float(lr_mult),
            "eff_lr": float(self.euclidean_optimizer.param_groups[0]["lr"]),
            "eff_lr_a": float(eff_lr_a),
            "max_stiefel_error": max_err,
            "mean_stiefel_error": mean_err,
            "num_a_updated": float(num_a_updated),
            "num_b_updated": float(num_b_updated),
            "num_extra_updated": float(num_extra_updated),
            "layer_grad_norms": layer_grad_norms,
        }


# ============================================================================
# 4. Automated Loop 1 — Verifier-Gated Rejection-Sampling / Advantage Tuner
# ============================================================================


@dataclass
class CandidateCompletion:
    """Candidate System-2 completion paired with empirical episode transitions for retrodiction gating."""

    prompt_ids: Union[torch.Tensor, Sequence[int]]
    completion_ids: Union[torch.Tensor, Sequence[int]]
    completion_text: str
    transitions: Sequence[ObservedTransition]
    vision_margin: float = 0.0
    source_tag: str = "synthetic"
    split: str = "train"
    game_id: Optional[str] = None


@dataclass
class ScoredCandidate:
    """Verification & advantage-scoring output for a single `CandidateCompletion`."""

    candidate: CandidateCompletion
    accepted: bool
    parsed_rules: List[DSLRule] = field(default_factory=list)
    verified_rules: List[DSLRule] = field(default_factory=list)
    rejected_rules: List[DSLRule] = field(default_factory=list)
    mean_retrodiction_acc: float = 0.0
    min_retrodiction_acc: float = 0.0
    total_support: int = 0
    vision_margin: float = 0.0
    reward: float = 0.0
    advantage: float = 0.0
    rejection_reason: str = ""
    leakage_blocked: bool = False


@dataclass
class AutoTuneStepReceipt:
    """Structured telemetry receipt returned by `VerifierGatedAutoTuner.tune_step`."""

    updated: bool
    rolled_back: bool
    num_candidates: int
    num_accepted: int
    num_rejected: int
    num_leakage_blocked: int
    nll_loss: float
    kl_loss: float
    total_loss: float
    val_loss_before: Optional[float]
    val_loss_after: Optional[float]
    max_stiefel_error: float
    grad_norm: float
    reason: str
    scored_candidates: List[ScoredCandidate] = field(default_factory=list)
    apex_neg_loss: float = 0.0
    layer_grad_norms: Dict[str, float] = field(default_factory=dict)


def _to_1d_long_tensor(ids: Union[torch.Tensor, Sequence[int]], device: torch.device) -> torch.Tensor:
    if isinstance(ids, torch.Tensor):
        t = ids.detach().to(device=device, dtype=torch.long)
        if t.dim() == 2 and t.shape[0] == 1:
            t = t.squeeze(0)
        if t.dim() != 1:
            raise ValueError(f"Expected 1D token ID sequence, got shape {tuple(t.shape)}.")
        return t
    return torch.tensor(list(ids), device=device, dtype=torch.long)


class VerifierGatedAutoTuner:
    """
    Automated Loop 1: Verifier-Gated Rejection-Sampling & Advantage-Weighted Stiefel-LoRA Tuner.

    - Parses candidate completions via `darksnail.arc3_system2.parse_dsl_hypotheses`.
    - Verifies every parsed rule against observed episode transitions via
      `darksnail.arc3_system2.verify_hypothesis_retrodiction`.
    - Strictly guards against test-set / held-out game-ID leakage.
    - Computes frozen Step-0 reference logits in-place via `adapters_enabled(model, False)`
      (zero duplicate 31B model copy in VRAM!) for forward-KL anchoring.
    - Enforces an automatic non-regression validation gate with snapshot rollback.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        step_manager: Optional[StiefelLoRAStepManager] = None,
        lr: float = 1e-3,
        lr_a: Optional[float] = None,
        weight_decay: float = 0.0,
        landing_lambda: float = 1.0 / 3.0,
        max_grad_norm: float = 1.0,
        per_layer_max_grad_norm: Optional[float] = None,
        cosine_total_steps: Optional[int] = None,
        min_lr_ratio: float = 0.1,
        held_out_game_ids: Optional[Sequence[str]] = None,
        forbidden_source_tags: Optional[Sequence[str]] = None,
        strict_leakage_raise: bool = False,
    ):
        self.model = model
        self.step_manager = (
            step_manager
            if step_manager is not None
            else StiefelLoRAStepManager(
                model,
                lr=lr,
                lr_a=lr_a,
                weight_decay=weight_decay,
                landing_lambda=landing_lambda,
                max_grad_norm=max_grad_norm,
                per_layer_max_grad_norm=per_layer_max_grad_norm,
                cosine_total_steps=cosine_total_steps,
                min_lr_ratio=min_lr_ratio,
            )
        )
        self.held_out_game_ids: set = {str(g).strip().lower() for g in (held_out_game_ids or [])}
        self.forbidden_tokens: set = {
            str(t).strip().lower()
            for t in (
                DEFAULT_FORBIDDEN_SPLIT_TOKENS
                if forbidden_source_tags is None
                else forbidden_source_tags
            )
        }
        self.strict_leakage_raise = bool(strict_leakage_raise)
        self.history: List[AutoTuneStepReceipt] = []

    def _check_leakage_guard(self, cand: CandidateCompletion) -> Optional[str]:
        """Returns a non-empty reason string if `cand` belongs to a held-out/eval split or game ID."""
        if cand.game_id is not None and str(cand.game_id).strip().lower() in self.held_out_game_ids:
            return f"leakage_guard:held_out_game_id({cand.game_id})"

        for field_name, raw_val in (("source_tag", cand.source_tag), ("split", cand.split)):
            norm = str(raw_val or "").strip().lower()
            if not norm:
                continue
            tokens = set(re.split(r"[^a-z0-9]+", norm))
            if norm in self.forbidden_tokens or (tokens & self.forbidden_tokens):
                return f"leakage_guard:forbidden_{field_name}({raw_val})"
            if "held_out" in norm or "held-out" in norm or "heldout" in norm:
                return f"leakage_guard:forbidden_{field_name}({raw_val})"
        return None

    def score_candidates(
        self,
        candidates: Sequence[CandidateCompletion],
        *,
        min_retrodiction_acc: float = 1.0,
        min_vision_margin: float = 0.0,
        strict_retrodiction: bool = True,
        require_all_rules_verified: bool = True,
    ) -> List[ScoredCandidate]:
        """
        Parses and retrodiction-verifies each `CandidateCompletion` using `darksnail.arc3_system2`,
        rejecting leakage-tagged, unparseable, ungrounded, or counterexample-failing completions,
        and assigning strictly positive advantage weights to verified winners.
        """
        scored: List[ScoredCandidate] = []
        min_acc_req = float(min_retrodiction_acc)
        min_vis_req = float(min_vision_margin)

        for cand in candidates:
            leak_reason = self._check_leakage_guard(cand)
            if leak_reason is not None:
                if self.strict_leakage_raise:
                    raise ValueError(f"Blocked candidate under leakage guard: {leak_reason}")
                scored.append(
                    ScoredCandidate(
                        candidate=cand,
                        accepted=False,
                        vision_margin=float(cand.vision_margin),
                        rejection_reason=leak_reason,
                        leakage_blocked=True,
                    )
                )
                continue

            v_margin = float(cand.vision_margin)
            if v_margin < min_vis_req:
                scored.append(
                    ScoredCandidate(
                        candidate=cand,
                        accepted=False,
                        vision_margin=v_margin,
                        rejection_reason=f"vision_margin_below_threshold({v_margin:.4f}<{min_vis_req:.4f})",
                    )
                )
                continue

            parsed = parse_dsl_hypotheses(cand.completion_text)
            if not parsed:
                scored.append(
                    ScoredCandidate(
                        candidate=cand,
                        accepted=False,
                        vision_margin=v_margin,
                        rejection_reason="no_parseable_dsl_rules",
                    )
                )
                continue

            verified: List[DSLRule] = []
            rejected: List[DSLRule] = []
            accs: List[float] = []
            total_support = 0
            for rule in parsed:
                ok, acc, support = verify_hypothesis_retrodiction(
                    rule,
                    cand.transitions,
                    strict_retrodiction=strict_retrodiction,
                )
                accs.append(float(acc))
                total_support += int(support)
                if ok and float(acc) >= min_acc_req:
                    verified.append(rule)
                else:
                    rejected.append(rule)

            mean_acc = sum(accs) / float(len(accs))
            min_acc = min(accs)

            if require_all_rules_verified and rejected:
                scored.append(
                    ScoredCandidate(
                        candidate=cand,
                        accepted=False,
                        parsed_rules=parsed,
                        verified_rules=verified,
                        rejected_rules=rejected,
                        mean_retrodiction_acc=mean_acc,
                        min_retrodiction_acc=min_acc,
                        total_support=total_support,
                        vision_margin=v_margin,
                        rejection_reason=f"failed_retrodiction(rejected={len(rejected)}/{len(parsed)})",
                    )
                )
                continue

            if not verified:
                scored.append(
                    ScoredCandidate(
                        candidate=cand,
                        accepted=False,
                        parsed_rules=parsed,
                        verified_rules=verified,
                        rejected_rules=rejected,
                        mean_retrodiction_acc=mean_acc,
                        min_retrodiction_acc=min_acc,
                        total_support=total_support,
                        vision_margin=v_margin,
                        rejection_reason="no_verified_rules",
                    )
                )
                continue

            if min_acc < min_acc_req or mean_acc < min_acc_req:
                scored.append(
                    ScoredCandidate(
                        candidate=cand,
                        accepted=False,
                        parsed_rules=parsed,
                        verified_rules=verified,
                        rejected_rules=rejected,
                        mean_retrodiction_acc=mean_acc,
                        min_retrodiction_acc=min_acc,
                        total_support=total_support,
                        vision_margin=v_margin,
                        rejection_reason=f"retrodiction_acc_below_threshold({min_acc:.4f}<{min_acc_req:.4f})",
                    )
                )
                continue

            reward = (
                mean_acc
                + 0.15 * math.log1p(float(total_support))
                + 0.10 * float(len(verified))
                + 0.10 * max(0.0, v_margin)
            )
            scored.append(
                ScoredCandidate(
                    candidate=cand,
                    accepted=True,
                    parsed_rules=parsed,
                    verified_rules=verified,
                    rejected_rules=rejected,
                    mean_retrodiction_acc=mean_acc,
                    min_retrodiction_acc=min_acc,
                    total_support=total_support,
                    vision_margin=v_margin,
                    reward=reward,
                )
            )

        # Compute strictly positive advantage weights across accepted winners
        winners = [sc for sc in scored if sc.accepted]
        if len(winners) == 1:
            winners[0].advantage = 1.0
        elif len(winners) > 1:
            rewards = [w.reward for w in winners]
            mean_r = sum(rewards) / float(len(rewards))
            var_r = sum((r - mean_r) ** 2 for r in rewards) / float(len(rewards))
            std_r = math.sqrt(var_r)
            raw_adv = [
                max(0.1, 1.0 + ((w.reward - mean_r) / (std_r + 1e-6)) * 0.5)
                for w in winners
            ]
            mean_adv = sum(raw_adv) / float(len(raw_adv))
            for w, a in zip(winners, raw_adv):
                w.advantage = a / max(mean_adv, 1e-8)

        return scored

    def _evaluate_single_batch_loss(
        self,
        batch: Union[torch.Tensor, Mapping[str, torch.Tensor]],
        dev: torch.device,
    ) -> float:
        if isinstance(batch, torch.Tensor):
            input_ids = batch.to(device=dev, dtype=torch.long)
            if input_ids.dim() == 1:
                input_ids = input_ids.unsqueeze(0)
            if input_ids.shape[1] < 2:
                raise ValueError(
                    f"Validation tensor must have sequence length >= 2, got shape {tuple(input_ids.shape)}."
                )
            logits = _extract_logits(_forward_model(self.model, input_ids)).float()
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            return float(
                F.cross_entropy(
                    shift_logits.view(-1, shift_logits.shape[-1]),
                    shift_labels.view(-1),
                ).item()
            )

        if isinstance(batch, Mapping):
            input_ids = batch["input_ids"].to(device=dev, dtype=torch.long)
            if input_ids.dim() == 1:
                input_ids = input_ids.unsqueeze(0)
            if input_ids.shape[1] < 2:
                raise ValueError(
                    f"Validation input_ids must have sequence length >= 2, got shape {tuple(input_ids.shape)}."
                )
            attn_mask = batch.get("attention_mask", None)
            if isinstance(attn_mask, torch.Tensor):
                attn_mask = attn_mask.to(device=dev)
            labels = batch.get("labels", input_ids).to(device=dev, dtype=torch.long)
            if labels.dim() == 1:
                labels = labels.unsqueeze(0)
            logits = _extract_logits(
                _forward_model(self.model, input_ids, attention_mask=attn_mask)
            ).float()
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            return float(
                F.cross_entropy(
                    shift_logits.view(-1, shift_logits.shape[-1]),
                    shift_labels.view(-1),
                    ignore_index=-100,
                ).item()
            )

        raise TypeError(f"Unsupported validation batch element type: {type(batch).__name__}")

    @torch.no_grad()
    def evaluate_loss(
        self,
        val_batch: Union[
            torch.Tensor,
            Mapping[str, torch.Tensor],
            Sequence[Union[torch.Tensor, Mapping[str, torch.Tensor], CandidateCompletion]],
        ],
    ) -> float:
        """
        Evaluates mean causal-LM NLL on `val_batch` with current adapters enabled.

        Accepts:
          - `torch.Tensor` of shape `(B, T)` (`input_ids`),
          - `Mapping` with `"input_ids"` (and optional `"labels"`, `"attention_mask"`),
          - `(input_ids, labels)` tuple when `labels` carries `-100` ignore masks,
          - non-empty `list` or `tuple` (or `Sequence`) of `torch.Tensor` / `Mapping` batches
            (e.g. `build_balanced_val_batches(...)`), returning the exact mean cross-entropy
            loss across all validation batches,
          - `Sequence[CandidateCompletion]` (completion-only NLL).
        """
        dev = _get_module_device(self.model)
        with adapters_enabled(self.model, True):
            if isinstance(val_batch, (torch.Tensor, Mapping)):
                return self._evaluate_single_batch_loss(val_batch, dev)

            if (
                isinstance(val_batch, tuple)
                and len(val_batch) == 2
                and isinstance(val_batch[0], torch.Tensor)
                and isinstance(val_batch[1], torch.Tensor)
                and val_batch[0].shape == val_batch[1].shape
                and val_batch[1].numel() > 0
                and int(val_batch[1].min().item()) < 0
            ):
                input_ids = val_batch[0].to(device=dev, dtype=torch.long)
                labels = val_batch[1].to(device=dev, dtype=torch.long)
                if input_ids.dim() == 1:
                    input_ids = input_ids.unsqueeze(0)
                if labels.dim() == 1:
                    labels = labels.unsqueeze(0)
                logits = _extract_logits(_forward_model(self.model, input_ids)).float()
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                return float(
                    F.cross_entropy(
                        shift_logits.view(-1, shift_logits.shape[-1]),
                        shift_labels.view(-1),
                        ignore_index=-100,
                    ).item()
                )

            if isinstance(val_batch, Sequence) and not isinstance(val_batch, (str, bytes)):
                if len(val_batch) == 0:
                    raise ValueError("Validation batch sequence must be non-empty.")

                if isinstance(val_batch[0], CandidateCompletion):
                    losses: List[float] = []
                    for cand in val_batch:
                        if not isinstance(cand, CandidateCompletion):
                            raise TypeError(
                                f"Mixed CandidateCompletion and {type(cand).__name__} in val_batch."
                            )
                        p_ids = _to_1d_long_tensor(cand.prompt_ids, dev)
                        c_ids = _to_1d_long_tensor(cand.completion_ids, dev)
                        if c_ids.numel() == 0:
                            continue
                        full_ids = torch.cat([p_ids, c_ids], dim=0).unsqueeze(0)
                        if full_ids.shape[1] < 2:
                            continue
                        logits = _extract_logits(_forward_model(self.model, full_ids)).float()
                        lp = int(p_ids.numel())
                        if lp > 0:
                            pred_logits = logits[:, lp - 1 : lp + int(c_ids.numel()) - 1, :]
                            targets = c_ids.unsqueeze(0)
                        else:
                            pred_logits = logits[:, :-1, :]
                            targets = c_ids[1:].unsqueeze(0)
                        loss_val = F.cross_entropy(
                            pred_logits.reshape(-1, pred_logits.shape[-1]),
                            targets.reshape(-1),
                        )
                        losses.append(float(loss_val.item()))
                    if not losses:
                        raise ValueError("Validation CandidateCompletion sequence had no scoreable tokens.")
                    return sum(losses) / float(len(losses))

                if isinstance(val_batch[0], (torch.Tensor, Mapping)):
                    batch_losses = [
                        self._evaluate_single_batch_loss(item, dev) for item in val_batch
                    ]
                    return sum(batch_losses) / float(len(batch_losses))

        raise TypeError(f"Unsupported val_batch type: {type(val_batch).__name__}")

    def tune_step(
        self,
        candidates: Sequence[CandidateCompletion],
        *,
        val_batch: Optional[
            Union[
                torch.Tensor,
                Mapping[str, torch.Tensor],
                Sequence[Union[torch.Tensor, Mapping[str, torch.Tensor], CandidateCompletion]],
            ]
        ] = None,
        beta_kl: float = 0.05,
        min_retrodiction_acc: float = 1.0,
        min_vision_margin: float = 0.0,
        max_val_regression: float = 1e-4,
        strict_retrodiction: bool = True,
        require_all_rules_verified: bool = True,
        apex_neg_weight: float = 0.0,
        apex_beta: float = 0.5,
        max_negatives: int = 16,
        apex_mask_shared_prefix: bool = True,
        use_asft_weighting: bool = False,
    ) -> AutoTuneStepReceipt:
        """
        Executes one verifier-gated, KL-anchored Stiefel-LoRA fine-tuning step with optional
        ASFT probability weighting (arXiv:2611.38977v1), APEX contrastive negative push
        (arXiv:2612.28864v1), pre-clip layer grad-norm telemetry, and automatic non-regression
        validation rollback.
        """
        if float(apex_neg_weight) < 0.0:
            raise ValueError(f"apex_neg_weight must be >= 0.0, got {apex_neg_weight}.")
        if float(apex_beta) <= 0.0:
            raise ValueError(f"apex_beta must be > 0.0, got {apex_beta}.")
        scored = self.score_candidates(
            candidates,
            min_retrodiction_acc=min_retrodiction_acc,
            min_vision_margin=min_vision_margin,
            strict_retrodiction=strict_retrodiction,
            require_all_rules_verified=require_all_rules_verified,
        )
        winners = [sc for sc in scored if sc.accepted and sc.advantage > 0.0]
        num_leak = sum(1 for sc in scored if sc.leakage_blocked)
        num_acc = len(winners)
        num_rej = len(scored) - num_acc

        if not winners:
            receipt = AutoTuneStepReceipt(
                updated=False,
                rolled_back=False,
                num_candidates=len(scored),
                num_accepted=0,
                num_rejected=num_rej,
                num_leakage_blocked=num_leak,
                nll_loss=0.0,
                kl_loss=0.0,
                total_loss=0.0,
                val_loss_before=None,
                val_loss_after=None,
                max_stiefel_error=self.step_manager.max_stiefel_error(),
                grad_norm=0.0,
                reason="no_verified_winners",
                scored_candidates=scored,
                apex_neg_loss=0.0,
                layer_grad_norms={},
            )
            self.history.append(receipt)
            return receipt

        val_loss_before: Optional[float] = None
        snapshot: Optional[Dict[str, Any]] = None
        if val_batch is not None:
            val_loss_before = self.evaluate_loss(val_batch)
            snapshot = self.step_manager.snapshot_state()

        dev = _get_module_device(self.model)
        total_adv = sum(w.advantage for w in winners)
        nll_total_val = 0.0
        kl_total_val = 0.0
        apex_neg_loss_val = 0.0
        valid_terms = 0

        self.step_manager.zero_grad(set_to_none=True)

        for w in winners:
            p_ids = _to_1d_long_tensor(w.candidate.prompt_ids, dev)
            c_ids = _to_1d_long_tensor(w.candidate.completion_ids, dev)
            if c_ids.numel() == 0:
                continue
            full_ids = torch.cat([p_ids, c_ids], dim=0).unsqueeze(0)
            if full_ids.shape[1] < 2:
                continue

            lp = int(p_ids.numel())
            lc = int(c_ids.numel())

            # Frozen Step-0 reference logits computed in-place (ZERO duplicate 31B model in VRAM!)
            with torch.no_grad(), adapters_enabled(self.model, False):
                ref_logits = _extract_logits(_forward_model(self.model, full_ids)).detach()

            # Student logits with Stiefel-LoRA adapters enabled
            with adapters_enabled(self.model, True):
                cur_logits = _extract_logits(_forward_model(self.model, full_ids))

            if lp > 0:
                cur_slice = cur_logits[:, lp - 1 : lp + lc - 1, :].float()
                ref_slice = ref_logits[:, lp - 1 : lp + lc - 1, :].float()
                target_slice = c_ids.unsqueeze(0)
            else:
                cur_slice = cur_logits[:, :-1, :].float()
                ref_slice = ref_logits[:, :-1, :].float()
                target_slice = c_ids[1:].unsqueeze(0)

            if use_asft_weighting:
                # ASFT (arXiv:2611.38977v1): stopgrad probability weighting w_t = p_cur(y_t).detach()
                per_tok_nll = F.cross_entropy(
                    cur_slice.reshape(-1, cur_slice.shape[-1]),
                    target_slice.reshape(-1),
                    reduction="none",
                )
                w_t = torch.exp(-per_tok_nll.detach()).clamp(min=0.05, max=1.0)
                w_t = w_t / w_t.mean().clamp(min=1e-8)
                nll_i = (w_t * per_tok_nll).mean()
            else:
                nll_i = F.cross_entropy(
                    cur_slice.reshape(-1, cur_slice.shape[-1]),
                    target_slice.reshape(-1),
                )

            log_p_ref = F.log_softmax(ref_slice, dim=-1)
            p_ref = log_p_ref.exp()
            log_p_cur = F.log_softmax(cur_slice, dim=-1)
            kl_i = (p_ref * (log_p_ref - log_p_cur)).sum(dim=-1).mean()

            weight_i = float(w.advantage) / max(float(total_adv), 1e-8)
            weighted_nll = nll_i * weight_i
            weighted_kl = kl_i * weight_i
            loss_i = weighted_nll + float(beta_kl) * weighted_kl
            # Per-winner backward frees activation graphs immediately (16x lower peak VRAM)
            loss_i.backward()

            nll_total_val += float(weighted_nll.detach().item())
            kl_total_val += float(weighted_kl.detach().item())
            valid_terms += 1

        if valid_terms == 0:
            receipt = AutoTuneStepReceipt(
                updated=False,
                rolled_back=False,
                num_candidates=len(scored),
                num_accepted=num_acc,
                num_rejected=num_rej,
                num_leakage_blocked=num_leak,
                nll_loss=0.0,
                kl_loss=0.0,
                total_loss=0.0,
                val_loss_before=val_loss_before,
                val_loss_after=val_loss_before,
                max_stiefel_error=self.step_manager.max_stiefel_error(),
                grad_norm=0.0,
                reason="no_valid_completion_tokens",
                scored_candidates=scored,
                apex_neg_loss=0.0,
                layer_grad_norms={},
            )
            self.history.append(receipt)
            return receipt

        # Optional APEX contrastive negative push (arXiv:2612.28864v1) on non-leakage rejected candidates
        if float(apex_neg_weight) > 0.0 and int(max_negatives) > 0:
            winner_seqs_by_prompt: Dict[Tuple[int, ...], List[List[int]]] = {}
            if apex_mask_shared_prefix:
                for w in winners:
                    p_key = tuple(int(t) for t in _to_1d_long_tensor(w.candidate.prompt_ids, torch.device("cpu")).tolist())
                    c_list = [int(t) for t in _to_1d_long_tensor(w.candidate.completion_ids, torch.device("cpu")).tolist()]
                    if c_list:
                        winner_seqs_by_prompt.setdefault(p_key, []).append(c_list)

            neg_cap = int(max_negatives)
            valid_negatives: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
            for sc in scored:
                if sc.accepted or sc.leakage_blocked:
                    continue
                # Defense-in-depth: strictly NEVER train on leakage-blocked candidates
                if self._check_leakage_guard(sc.candidate) is not None:
                    continue
                p_ids = _to_1d_long_tensor(sc.candidate.prompt_ids, dev)
                c_ids = _to_1d_long_tensor(sc.candidate.completion_ids, dev)
                if c_ids.numel() == 0:
                    continue
                if int(p_ids.numel()) + int(c_ids.numel()) < 2:
                    continue

                shared_prefix = 0
                if apex_mask_shared_prefix and winner_seqs_by_prompt:
                    p_key = tuple(int(t) for t in p_ids.detach().cpu().tolist())
                    pos_seqs = winner_seqs_by_prompt.get(p_key)
                    if pos_seqs:
                        neg_list = [int(t) for t in c_ids.detach().cpu().tolist()]
                        for pos_list in pos_seqs:
                            lcp = 0
                            lim = min(len(neg_list), len(pos_list))
                            while lcp < lim and neg_list[lcp] == pos_list[lcp]:
                                lcp += 1
                            if lcp > shared_prefix:
                                shared_prefix = lcp
                target_len = int(c_ids.numel()) if int(p_ids.numel()) > 0 else max(0, int(c_ids.numel()) - 1)
                eff_start = shared_prefix if int(p_ids.numel()) > 0 else max(0, shared_prefix - 1)
                if eff_start >= target_len:
                    # Entire negative completion is an exact prefix of a verified winner; skip pushing it down!
                    continue
                valid_negatives.append((p_ids, c_ids, eff_start))
                if len(valid_negatives) >= neg_cap:
                    break

            if valid_negatives:
                neg_scale = float(apex_neg_weight) / float(max(1, len(valid_negatives)))
                beta_val = float(apex_beta)
                for p_ids, c_ids, eff_start in valid_negatives:
                    full_ids = torch.cat([p_ids, c_ids], dim=0).unsqueeze(0)
                    lp = int(p_ids.numel())
                    lc = int(c_ids.numel())

                    with torch.no_grad(), adapters_enabled(self.model, False):
                        ref_logits = _extract_logits(_forward_model(self.model, full_ids)).detach()

                    with adapters_enabled(self.model, True):
                        cur_logits = _extract_logits(_forward_model(self.model, full_ids))

                    if lp > 0:
                        cur_slice = cur_logits[:, lp - 1 : lp + lc - 1, :].float()
                        ref_slice = ref_logits[:, lp - 1 : lp + lc - 1, :].float()
                        target_slice = c_ids.unsqueeze(0)
                    else:
                        cur_slice = cur_logits[:, :-1, :].float()
                        ref_slice = ref_logits[:, :-1, :].float()
                        target_slice = c_ids[1:].unsqueeze(0)

                    # Mask out leading tokens shared with an accepted winner (e.g. `@latch_guard(...)`)
                    cur_div = cur_slice[:, eff_start:, :]
                    ref_div = ref_slice[:, eff_start:, :]
                    tgt_div = target_slice[:, eff_start:]

                    logp_cur = -F.cross_entropy(
                        cur_div.reshape(-1, cur_div.shape[-1]),
                        tgt_div.reshape(-1),
                    )
                    with torch.no_grad():
                        logp_ref = -F.cross_entropy(
                            ref_div.reshape(-1, ref_div.shape[-1]),
                            tgt_div.reshape(-1),
                        )

                    delta_neg = logp_cur - logp_ref
                    loss_neg_i = -F.logsigmoid(-beta_val * delta_neg)
                    # Immediate per-negative backward preserves O(1)-graph peak VRAM
                    (loss_neg_i * neg_scale).backward()
                    apex_neg_loss_val += float(loss_neg_i.detach().item()) / float(len(valid_negatives))

        total_loss_val = (
            nll_total_val
            + float(beta_kl) * kl_total_val
            + float(apex_neg_weight) * apex_neg_loss_val
        )
        step_stats = self.step_manager.step()
        layer_grad_norms = dict(step_stats.get("layer_grad_norms", {}))

        val_loss_after: Optional[float] = None
        rolled_back = False
        updated = True
        reason = "ok"

        if val_batch is not None and val_loss_before is not None and snapshot is not None:
            val_loss_after = self.evaluate_loss(val_batch)
            if (
                math.isnan(val_loss_after)
                or math.isinf(val_loss_after)
                or val_loss_after > (val_loss_before + float(max_val_regression))
            ):
                self.step_manager.restore_state(snapshot)
                rolled_back = True
                updated = False
                reason = (
                    f"val_regression_rollback({val_loss_after:.6f}>"
                    f"{val_loss_before:.6f}+{float(max_val_regression):.6f})"
                )

        receipt = AutoTuneStepReceipt(
            updated=updated,
            rolled_back=rolled_back,
            num_candidates=len(scored),
            num_accepted=num_acc,
            num_rejected=num_rej,
            num_leakage_blocked=num_leak,
            nll_loss=nll_total_val,
            kl_loss=kl_total_val,
            total_loss=total_loss_val,
            val_loss_before=val_loss_before,
            val_loss_after=val_loss_after,
            max_stiefel_error=self.step_manager.max_stiefel_error(),
            grad_norm=float(step_stats["grad_norm"]),
            reason=reason,
            scored_candidates=scored,
            apex_neg_loss=apex_neg_loss_val,
            layer_grad_norms=layer_grad_norms,
        )
        self.history.append(receipt)
        return receipt

    @torch.no_grad()
    def collect_on_policy_candidates(
        self,
        episodes: Sequence[Any],
        tokenizer: Any,
        *,
        encode_prompt_fn: Callable[[Any, Any], Sequence[int]],
        num_samples: int = 2,
        temperature: float = 0.6,
        top_p: float = 0.9,
        max_new_tokens: int = 64,
        pad_token_id: Optional[int] = None,
        min_retrodiction_acc: float = 1.0,
        strict_retrodiction: bool = True,
    ) -> Tuple[List[CandidateCompletion], Dict[str, Any]]:
        """
        Generates live on-policy `K`-sample rollouts via `model.generate(...)` for each
        duck-typed episode (`.transitions`, `.source_tag`, `.split`, optional `.episode_id`),
        decodes & deduplicates per episode, wraps them into `CandidateCompletion` objects,
        and scores them via strict retrodiction to produce on-policy self-play telemetry.

        Safely saves/restores `model.training` and gradient checkpointing state in `try/finally`.
        """
        k_samples = int(num_samples)
        if k_samples <= 0:
            raise ValueError(f"num_samples must be > 0, got {num_samples}.")
        max_new = int(max_new_tokens)
        if max_new <= 0:
            raise ValueError(f"max_new_tokens must be > 0, got {max_new_tokens}.")
        temp = float(temperature)
        if temp < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}.")

        episode_list = list(episodes)
        if not episode_list:
            return [], {
                "num_episodes": 0,
                "num_rollouts": 0,
                "num_unique_rollouts": 0,
                "num_on_policy_verified": 0,
                "num_on_policy_rejected": 0,
                "on_policy_verify_rate": 0.0,
            }

        eff_pad_id = pad_token_id
        cfg = getattr(self.model, "config", None)
        text_cfg = getattr(cfg, "text_config", None) if cfg is not None else None
        gen_cfg = getattr(self.model, "generation_config", None)
        for src_obj in (tokenizer, gen_cfg, cfg, text_cfg):
            if eff_pad_id is not None:
                break
            if src_obj is not None:
                eff_pad_id = getattr(src_obj, "pad_token_id", None)
        for src_obj in (tokenizer, gen_cfg, cfg, text_cfg):
            if eff_pad_id is not None:
                break
            if src_obj is not None:
                eff_pad_id = getattr(src_obj, "eos_token_id", None)
        if isinstance(eff_pad_id, (list, tuple)):
            eff_pad_id = eff_pad_id[0] if eff_pad_id else None
        eff_pad_id_int: Optional[int] = int(eff_pad_id) if eff_pad_id is not None else None

        eos_ids: set = set()
        for src_obj in (tokenizer, gen_cfg, cfg, text_cfg):
            if src_obj is None:
                continue
            raw_eos = getattr(src_obj, "eos_token_id", None)
            if isinstance(raw_eos, (list, tuple, set)):
                for item in raw_eos:
                    if item is not None:
                        eos_ids.add(int(item))
            elif raw_eos is not None:
                eos_ids.add(int(raw_eos))

        was_training = bool(self.model.training)
        gc_was_enabled = bool(getattr(self.model, "is_gradient_checkpointing", False))
        if not gc_was_enabled:
            for sub in (
                self.model,
                getattr(self.model, "model", None),
                getattr(self.model, "language_model", None),
            ):
                if sub is not None and bool(getattr(sub, "gradient_checkpointing", False)):
                    gc_was_enabled = True
                    break

        dev = _get_module_device(self.model)
        candidates: List[CandidateCompletion] = []
        num_rollouts = 0
        num_unique_rollouts = 0

        # Use sampling when temperature > 0.0; fall back cleanly to greedy decoding otherwise.
        do_sample = temp > 0.0
        eff_num_samples = k_samples if do_sample else 1

        try:
            if gc_was_enabled and callable(getattr(self.model, "gradient_checkpointing_disable", None)):
                self.model.gradient_checkpointing_disable()
            self.model.eval()

            with adapters_enabled(self.model, True):
                for ep in episode_list:
                    prompt_seq = encode_prompt_fn(ep, tokenizer)
                    prompt_ids_1d = _to_1d_long_tensor(prompt_seq, dev)
                    prompt_len = int(prompt_ids_1d.numel())
                    inp_t = prompt_ids_1d.unsqueeze(0)
                    attn_t = torch.ones_like(inp_t, dtype=torch.long)

                    gen_kwargs: Dict[str, Any] = {
                        "input_ids": inp_t,
                        "attention_mask": attn_t,
                        "max_new_tokens": max_new,
                        "do_sample": do_sample,
                        "num_return_sequences": eff_num_samples,
                        "use_cache": True,
                    }
                    if do_sample:
                        gen_kwargs["temperature"] = temp
                        gen_kwargs["top_p"] = float(top_p)
                    else:
                        gen_kwargs["temperature"] = None
                        gen_kwargs["top_p"] = None
                    if eff_pad_id_int is not None:
                        gen_kwargs["pad_token_id"] = eff_pad_id_int

                    out_ids = self.model.generate(**gen_kwargs)
                    if hasattr(out_ids, "sequences"):
                        out_ids = out_ids.sequences
                    if isinstance(out_ids, torch.Tensor) and out_ids.dim() == 1:
                        out_ids = out_ids.unsqueeze(0)

                    seen_texts: set = set()
                    ep_transitions = getattr(ep, "transitions", ())
                    ep_source_tag = str(getattr(ep, "source_tag", "synthetic"))
                    ep_split = str(getattr(ep, "split", "train"))
                    ep_game_id = getattr(ep, "game_id", None)
                    prompt_cpu = prompt_ids_1d.detach().cpu()

                    for row_idx in range(int(out_ids.shape[0])):
                        num_rollouts += 1
                        raw_gen = [
                            int(tok)
                            for tok in out_ids[row_idx, prompt_len:].detach().cpu().tolist()
                        ]
                        # Strip trailing pad tokens first
                        if eff_pad_id_int is not None:
                            while raw_gen and raw_gen[-1] == eff_pad_id_int:
                                raw_gen.pop()
                        # Truncate at first EOS token (and strip any trailing EOS/pad)
                        if eos_ids:
                            for cut_idx, tok in enumerate(raw_gen):
                                if tok in eos_ids:
                                    raw_gen = raw_gen[:cut_idx]
                                    break
                        if eff_pad_id_int is not None:
                            while raw_gen and raw_gen[-1] == eff_pad_id_int:
                                raw_gen.pop()

                        try:
                            decoded = tokenizer.decode(raw_gen, skip_special_tokens=True)
                        except TypeError:
                            decoded = tokenizer.decode(raw_gen)
                        completion_text = str(decoded).strip()

                        if completion_text in seen_texts:
                            continue
                        seen_texts.add(completion_text)
                        num_unique_rollouts += 1

                        candidates.append(
                            CandidateCompletion(
                                prompt_ids=prompt_cpu,
                                completion_ids=torch.tensor(raw_gen, dtype=torch.long),
                                completion_text=completion_text,
                                transitions=ep_transitions,
                                vision_margin=0.5,
                                source_tag=ep_source_tag,
                                split=ep_split,
                                game_id=ep_game_id,
                            )
                        )
        finally:
            if gc_was_enabled and callable(getattr(self.model, "gradient_checkpointing_enable", None)):
                try:
                    self.model.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                except TypeError:
                    self.model.gradient_checkpointing_enable()
            self.model.train(was_training)

        scored = self.score_candidates(
            candidates,
            min_retrodiction_acc=min_retrodiction_acc,
            strict_retrodiction=strict_retrodiction,
        )
        num_verified = sum(1 for sc in scored if sc.accepted)
        num_rejected = len(scored) - num_verified
        verify_rate = float(num_verified) / float(len(scored)) if scored else 0.0

        telemetry: Dict[str, Any] = {
            "num_episodes": len(episode_list),
            "num_rollouts": num_rollouts,
            "num_unique_rollouts": num_unique_rollouts,
            "num_on_policy_verified": num_verified,
            "num_on_policy_rejected": num_rejected,
            "on_policy_verify_rate": verify_rate,
        }
        return candidates, telemetry


# ============================================================================
# 5. Automated Loop 2 — Sparse-Attention-Aware Co-Adaptation Tuner
# ============================================================================


@dataclass
class SparseCoAdaptReceipt:
    """Structured telemetry receipt returned by `SparseCoAdaptationTuner.distill_step`."""

    updated: bool
    rolled_back: bool
    sparse_req_depth: int
    distill_mode: str
    joint_router: bool
    kl_loss: float
    aux_loss: float
    total_loss: float
    val_kl_before: Optional[float]
    val_kl_after: Optional[float]
    max_stiefel_error: float
    grad_norm: float
    reason: str
    layer_grad_norms: Dict[str, float] = field(default_factory=dict)


def _discover_router_modules(model: nn.Module) -> List[nn.Module]:
    routers: List[nn.Module] = []
    seen_ids: set = set()
    for mod in model.modules():
        for attr in ("router", "block_router", "topology_router"):
            router = getattr(mod, attr, None)
            if isinstance(router, nn.Module) and id(router) not in seen_ids:
                seen_ids.add(id(router))
                routers.append(router)
    return routers


def build_answer_focused_loss_mask(
    seq_len: int,
    prompt_len: int,
    *,
    question_tail_tokens: int = 16,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Builds a `[1, seq_len]` float32 binary mask targeting answer-generation (and optional trailing
    question/cue) logit positions in `full_ids = cat([prompt_ids, answer_ids])`:
      - Logit at index `t` predicts token `t + 1`.
      - When `answer_len = seq_len - prompt_len > 0`, marks `[start : seq_len - 1]` as `1.0`,
        where `start = max(0, prompt_len - 1 - max(0, question_tail_tokens))`.
      - When `answer_len <= 0` (prompt-only sequence), marks the trailing `max(1, question_tail_tokens)`
        positions as `1.0`.
    """
    s = int(seq_len)
    if s <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len}.")
    p = max(1, min(int(prompt_len), s))
    tail_q = max(0, int(question_tail_tokens))
    mask = torch.zeros((1, s), dtype=torch.float32, device=device)
    answer_len = s - p
    if answer_len > 0:
        start = max(0, (p - 1) - tail_q)
        end = s - 1  # logit at `s - 2` predicts final answer token `s - 1`
        if end <= start:
            end = min(s, start + 1)
        mask[:, start:end] = 1.0
    else:
        width = max(1, tail_q)
        start = max(0, s - width)
        mask[:, start:s] = 1.0
    return mask


class SparseCoAdaptationTuner:
    """
    Automated Loop 2: Sparse-Attention-Aware Co-Adaptation Tuner.

    Co-adapts `StiefelLoRALinear` adapters (and optionally `SurgicalGemma4Attention.router`
    weights when `joint_router=True`) on a frozen backbone so sparse execution
    (`surgical_req_depth=r`, e.g. `r=5`) matches the frozen dense teacher
    (`surgical_req_depth=0`, adapters disabled!) via forward-KL distillation over next-token
    logits (or hidden states) — requiring ZERO duplicate copy of the 31B base model in VRAM.

    Supports optional `loss_mask` (per-batch `[B, S]` mask) or `loss_tail_tokens` so distillation
    focuses strictly on answer-retrieval/trailing QA tokens instead of diluting gradients across
    thousands of raw article-prose tokens.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        sparse_req_depth: int = 5,
        lr: float = 1e-3,
        lr_a: Optional[float] = None,
        router_lr: float = 1e-3,
        weight_decay: float = 0.0,
        landing_lambda: float = 1.0 / 3.0,
        max_grad_norm: float = 1.0,
        per_layer_max_grad_norm: Optional[float] = None,
        cosine_total_steps: Optional[int] = None,
        min_lr_ratio: float = 0.1,
        joint_router: bool = False,
        distill_mode: Literal["logits", "hidden"] = "logits",
        temperature: float = 1.0,
        router_aux_weight: float = 0.05,
        loss_tail_tokens: Optional[int] = None,
        step_manager: Optional[StiefelLoRAStepManager] = None,
    ):
        if distill_mode not in ("logits", "hidden"):
            raise ValueError(f"distill_mode must be 'logits' or 'hidden', got '{distill_mode}'.")
        if float(temperature) <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        if loss_tail_tokens is not None and int(loss_tail_tokens) <= 0:
            raise ValueError(f"loss_tail_tokens must be None or > 0, got {loss_tail_tokens}.")

        self.model = model
        self.sparse_req_depth = int(sparse_req_depth)
        self.joint_router = bool(joint_router)
        self.distill_mode = distill_mode
        self.temperature = float(temperature)
        self.router_aux_weight = float(router_aux_weight)
        self.loss_tail_tokens: Optional[int] = (
            None if loss_tail_tokens is None else int(loss_tail_tokens)
        )
        self.routers: List[nn.Module] = _discover_router_modules(model)

        router_params: List[nn.Parameter] = []
        seen_param_ids: set = set()
        if self.joint_router:
            for router in self.routers:
                for p in router.parameters():
                    if id(p) in seen_param_ids:
                        continue
                    if p.is_floating_point() or p.is_complex():
                        p.requires_grad_(True)
                        seen_param_ids.add(id(p))
                        router_params.append(p)
        else:
            for router in self.routers:
                for p in router.parameters():
                    if p.requires_grad:
                        p.requires_grad_(False)

        self.router_params: List[nn.Parameter] = router_params

        self.step_manager = (
            step_manager
            if step_manager is not None
            else StiefelLoRAStepManager(
                model,
                lr=lr,
                lr_a=lr_a,
                weight_decay=weight_decay,
                landing_lambda=landing_lambda,
                max_grad_norm=max_grad_norm,
                per_layer_max_grad_norm=per_layer_max_grad_norm,
                cosine_total_steps=cosine_total_steps,
                min_lr_ratio=min_lr_ratio,
                extra_euclidean_params=self.router_params if self.joint_router else None,
                extra_lr=router_lr,
            )
        )
        self.history: List[SparseCoAdaptReceipt] = []

    @property
    def router_param_count(self) -> int:
        """Number of discovered trainable router parameter tensors managed under `joint_router`."""
        return len(self.router_params)

    def _resolve_effective_loss_mask(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        attention_mask: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Combines `loss_mask` (or `self.loss_tail_tokens`) with `attention_mask` into a `[B, S]` float32 mask."""
        attn_m: Optional[torch.Tensor] = None
        if attention_mask is not None:
            attn_m = attention_mask.to(device=device, dtype=torch.float32)
            if attn_m.dim() == 1:
                attn_m = attn_m.unsqueeze(0)

        eff: Optional[torch.Tensor] = None
        if loss_mask is not None:
            eff = loss_mask.to(device=device, dtype=torch.float32)
            if eff.dim() == 1:
                eff = eff.unsqueeze(0)
        elif self.loss_tail_tokens is not None and self.loss_tail_tokens < seq_len:
            tail_n = int(self.loss_tail_tokens)
            eff = torch.zeros((batch_size, seq_len), device=device, dtype=torch.float32)
            if attn_m is not None:
                for b_i in range(batch_size):
                    valid_idx = torch.nonzero(attn_m[b_i] > 0.0, as_tuple=False).squeeze(-1)
                    if valid_idx.numel() > 0:
                        eff[b_i, valid_idx[-tail_n:]] = 1.0
                    else:
                        eff[b_i, max(0, seq_len - tail_n) :] = 1.0
            else:
                eff[:, max(0, seq_len - tail_n) :] = 1.0

        if eff is not None and attn_m is not None:
            eff = eff * attn_m
        elif eff is None:
            eff = attn_m

        if eff is not None and float(eff.sum().item()) <= 0.0:
            return attn_m
        return eff

    def _compute_distill_loss(
        self,
        teacher_out: Any,
        student_out: Any,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        loss_mask: Optional[torch.Tensor] = None,
        chunk_tokens: int = 512,
    ) -> torch.Tensor:
        if self.distill_mode == "hidden":
            t_hid = _extract_last_hidden(teacher_out)
            s_hid = _extract_last_hidden(student_out)
            if t_hid is None or s_hid is None:
                raise ValueError(
                    "distill_mode='hidden' requires model output to expose `.hidden_states` "
                    "or `.last_hidden_state`."
                )
            diff_sq = (s_hid.float() - t_hid.detach().float()).pow(2).mean(dim=-1)
            eff_mask = self._resolve_effective_loss_mask(
                int(diff_sq.shape[0]),
                int(diff_sq.shape[1]),
                diff_sq.device,
                attention_mask=attention_mask,
                loss_mask=loss_mask,
            )
            if eff_mask is not None and eff_mask.dim() == 2:
                return (diff_sq * eff_mask).sum() / eff_mask.sum().clamp(min=1.0)
            return diff_sq.mean()

        # Token-chunked forward-KL prevents 32 GiB float32 [1, S, 262144] OOM spikes at S=2048..4096
        t_logits_raw = _extract_logits(teacher_out).detach()
        s_logits_raw = _extract_logits(student_out)
        T = float(self.temperature)
        inv_T = 1.0 / T
        scale_T2 = T * T
        batch_sz = int(s_logits_raw.shape[0]) if s_logits_raw.dim() >= 2 else 1
        seq_len = int(s_logits_raw.shape[1]) if s_logits_raw.dim() >= 2 else 1
        step_sz = max(1, int(chunk_tokens))

        eff_mask = (
            self._resolve_effective_loss_mask(
                batch_sz,
                seq_len,
                s_logits_raw.device,
                attention_mask=attention_mask,
                loss_mask=loss_mask,
            )
            if s_logits_raw.dim() >= 3
            else None
        )

        if s_logits_raw.dim() < 3 or seq_len <= step_sz:
            t_logits = t_logits_raw.float()
            s_logits = s_logits_raw.float()
            log_p_t = F.log_softmax(t_logits * inv_T, dim=-1)
            log_p_s = F.log_softmax(s_logits * inv_T, dim=-1)
            kl_per_tok = (log_p_t.exp() * (log_p_t - log_p_s)).sum(dim=-1) * scale_T2
            if eff_mask is not None and eff_mask.dim() == 2:
                return (kl_per_tok * eff_mask).sum() / eff_mask.sum().clamp(min=1.0)
            return kl_per_tok.mean()

        kl_sum = torch.zeros((), device=s_logits_raw.device, dtype=torch.float32)
        tok_denom = 0.0
        has_mask = eff_mask is not None and eff_mask.dim() == 2
        for t0 in range(0, seq_len, step_sz):
            t1 = min(seq_len, t0 + step_sz)
            if has_mask:
                m_c = eff_mask[:, t0:t1]  # type: ignore[index]
                m_sum = float(m_c.sum().item())
                if m_sum <= 0.0:
                    continue
            t_c = t_logits_raw[:, t0:t1, :].float()
            s_c = s_logits_raw[:, t0:t1, :].float()
            log_p_t = F.log_softmax(t_c * inv_T, dim=-1)
            log_p_s = F.log_softmax(s_c * inv_T, dim=-1)
            kl_c = (log_p_t.exp() * (log_p_t - log_p_s)).sum(dim=-1) * scale_T2
            if has_mask:
                kl_sum = kl_sum + (kl_c * m_c).sum()
                tok_denom += m_sum
            else:
                kl_sum = kl_sum + kl_c.sum()
                tok_denom += float(kl_c.numel())
            del t_c, s_c, log_p_t, log_p_s, kl_c
        return kl_sum / max(tok_denom, 1.0)

    def _collect_router_aux_loss(self, device: torch.device) -> torch.Tensor:
        aux_terms: List[torch.Tensor] = []
        if not self.joint_router or self.router_aux_weight <= 0.0:
            return torch.zeros((), device=device, dtype=torch.float32)
        for mod in self.model.modules():
            for attr in ("last_aux_loss", "aux_loss", "current_penalty"):
                val = getattr(mod, attr, None)
                if isinstance(val, torch.Tensor) and val.requires_grad and torch.isfinite(val).all():
                    aux_terms.append(val.float().mean())
        if not aux_terms:
            return torch.zeros((), device=device, dtype=torch.float32)
        return torch.stack(aux_terms).mean()

    @torch.no_grad()
    def evaluate_sparse_vs_dense_kl(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        sparse_req_depth: Optional[int] = None,
    ) -> float:
        """Measures current forward-KL divergence between sparse LoRA student and dense teacher."""
        dev = _get_module_device(self.model)
        ids = input_ids.to(device=dev, dtype=torch.long)
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        mask = attention_mask.to(device=dev) if isinstance(attention_mask, torch.Tensor) else None
        lmask = loss_mask.to(device=dev) if isinstance(loss_mask, torch.Tensor) else None
        r_depth = int(self.sparse_req_depth if sparse_req_depth is None else sparse_req_depth)
        need_hidden = self.distill_mode == "hidden"

        with adapters_enabled(self.model, False), surgical_depth_override(self.model, 0):
            teacher_out = _forward_model(
                self.model, ids, attention_mask=mask, output_hidden_states=need_hidden
            )
        with adapters_enabled(self.model, True), surgical_depth_override(self.model, r_depth):
            student_out = _forward_model(
                self.model, ids, attention_mask=mask, output_hidden_states=need_hidden
            )
        return float(
            self._compute_distill_loss(
                teacher_out, student_out, attention_mask=mask, loss_mask=lmask
            ).item()
        )

    def distill_step(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        sparse_req_depth: Optional[int] = None,
        val_input_ids: Optional[torch.Tensor] = None,
        val_attention_mask: Optional[torch.Tensor] = None,
        val_loss_mask: Optional[torch.Tensor] = None,
        max_val_regression: float = 1e-4,
    ) -> SparseCoAdaptReceipt:
        """
        Runs one in-place dense-teacher -> sparse-student distillation step:
          1. Frozen dense teacher: `adapters_enabled(model, False)` + `surgical_req_depth=0`.
          2. Sparse LoRA student: `adapters_enabled(model, True)` + `surgical_req_depth=r`.
          3. Updates Stiefel-LoRA adapters (and routers if `joint_router=True`) via `step_manager`.
          4. Optionally rolls back if `val_input_ids` KL regresses beyond `max_val_regression`.
        """
        dev = _get_module_device(self.model)
        ids = input_ids.to(device=dev, dtype=torch.long)
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        mask = attention_mask.to(device=dev) if isinstance(attention_mask, torch.Tensor) else None
        lmask = loss_mask.to(device=dev) if isinstance(loss_mask, torch.Tensor) else None
        r_depth = int(self.sparse_req_depth if sparse_req_depth is None else sparse_req_depth)
        need_hidden = self.distill_mode == "hidden"

        val_kl_before: Optional[float] = None
        snapshot: Optional[Dict[str, Any]] = None
        if val_input_ids is not None:
            val_kl_before = self.evaluate_sparse_vs_dense_kl(
                val_input_ids,
                attention_mask=val_attention_mask,
                loss_mask=val_loss_mask,
                sparse_req_depth=r_depth,
            )
            snapshot = self.step_manager.snapshot_state()

        # 1. Dense teacher pass (zero extra model copy in VRAM!)
        with torch.no_grad(), adapters_enabled(self.model, False), surgical_depth_override(self.model, 0):
            teacher_out = _forward_model(
                self.model, ids, attention_mask=mask, output_hidden_states=need_hidden
            )

        # 2. Sparse student pass with Stiefel-LoRA adapters enabled
        self.step_manager.zero_grad(set_to_none=True)
        with adapters_enabled(self.model, True), surgical_depth_override(self.model, r_depth):
            student_out = _forward_model(
                self.model, ids, attention_mask=mask, output_hidden_states=need_hidden
            )
            kl_loss = self._compute_distill_loss(
                teacher_out, student_out, attention_mask=mask, loss_mask=lmask
            )
            aux_loss = self._collect_router_aux_loss(device=kl_loss.device)
            total_loss = kl_loss + self.router_aux_weight * aux_loss
            total_loss.backward()
        kl_loss_val = float(kl_loss.detach().item())
        aux_loss_val = float(aux_loss.detach().item())
        total_loss_val = float(total_loss.detach().item())
        del teacher_out, student_out, kl_loss, aux_loss, total_loss

        step_stats = self.step_manager.step()
        layer_grad_norms = dict(step_stats.get("layer_grad_norms", {}))

        val_kl_after: Optional[float] = None
        rolled_back = False
        updated = True
        reason = "ok"

        if val_input_ids is not None and val_kl_before is not None and snapshot is not None:
            val_kl_after = self.evaluate_sparse_vs_dense_kl(
                val_input_ids,
                attention_mask=val_attention_mask,
                loss_mask=val_loss_mask,
                sparse_req_depth=r_depth,
            )
            if (
                math.isnan(val_kl_after)
                or math.isinf(val_kl_after)
                or val_kl_after > (val_kl_before + float(max_val_regression))
            ):
                self.step_manager.restore_state(snapshot)
                rolled_back = True
                updated = False
                reason = (
                    f"val_kl_regression_rollback({val_kl_after:.6f}>"
                    f"{val_kl_before:.6f}+{float(max_val_regression):.6f})"
                )

        receipt = SparseCoAdaptReceipt(
            updated=updated,
            rolled_back=rolled_back,
            sparse_req_depth=r_depth,
            distill_mode=self.distill_mode,
            joint_router=self.joint_router,
            kl_loss=kl_loss_val,
            aux_loss=aux_loss_val,
            total_loss=total_loss_val,
            val_kl_before=val_kl_before,
            val_kl_after=val_kl_after,
            max_stiefel_error=self.step_manager.max_stiefel_error(),
            grad_norm=float(step_stats["grad_norm"]),
            reason=reason,
            layer_grad_norms=layer_grad_norms,
        )
        self.history.append(receipt)
        return receipt

    def _distill_accum_step(
        self,
        micro_batches: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]],
        *,
        sparse_req_depth: Optional[int] = None,
        val_input_ids: Optional[torch.Tensor] = None,
        val_attention_mask: Optional[torch.Tensor] = None,
        val_loss_mask: Optional[torch.Tensor] = None,
        max_val_regression: float = 1e-4,
    ) -> SparseCoAdaptReceipt:
        """
        Runs one gradient-accumulated dense-teacher -> sparse-student distillation step across
        `micro_batches`, calling `.backward()` immediately per micro-batch to keep peak VRAM
        bounded on long-context (4096+ token) documents.
        """
        if not micro_batches:
            raise ValueError("micro_batches must be non-empty.")

        dev = _get_module_device(self.model)
        r_depth = int(self.sparse_req_depth if sparse_req_depth is None else sparse_req_depth)
        need_hidden = self.distill_mode == "hidden"

        val_kl_before: Optional[float] = None
        snapshot: Optional[Dict[str, Any]] = None
        if val_input_ids is not None:
            val_kl_before = self.evaluate_sparse_vs_dense_kl(
                val_input_ids,
                attention_mask=val_attention_mask,
                loss_mask=val_loss_mask,
                sparse_req_depth=r_depth,
            )
            snapshot = self.step_manager.snapshot_state()

        self.step_manager.zero_grad(set_to_none=True)
        accum_n = float(len(micro_batches))
        kl_total_val = 0.0
        aux_total_val = 0.0
        total_loss_val = 0.0

        for raw_ids, raw_mask, raw_lmask in micro_batches:
            ids = raw_ids.to(device=dev, dtype=torch.long)
            if ids.dim() == 1:
                ids = ids.unsqueeze(0)
            mask = raw_mask.to(device=dev) if isinstance(raw_mask, torch.Tensor) else None
            lmask = raw_lmask.to(device=dev) if isinstance(raw_lmask, torch.Tensor) else None

            # 1. Dense teacher pass (zero extra model copy in VRAM!)
            with torch.no_grad(), adapters_enabled(self.model, False), surgical_depth_override(self.model, 0):
                teacher_out = _forward_model(
                    self.model, ids, attention_mask=mask, output_hidden_states=need_hidden
                )

            # 2. Sparse student pass with Stiefel-LoRA adapters enabled + immediate backward
            with adapters_enabled(self.model, True), surgical_depth_override(self.model, r_depth):
                student_out = _forward_model(
                    self.model, ids, attention_mask=mask, output_hidden_states=need_hidden
                )
                kl_loss = self._compute_distill_loss(
                    teacher_out, student_out, attention_mask=mask, loss_mask=lmask
                )
                aux_loss = self._collect_router_aux_loss(device=kl_loss.device)
                micro_total = kl_loss + self.router_aux_weight * aux_loss
                (micro_total / accum_n).backward()

                kl_total_val += float(kl_loss.detach().item()) / accum_n
                aux_total_val += float(aux_loss.detach().item()) / accum_n
                total_loss_val += float(micro_total.detach().item()) / accum_n

            del teacher_out, student_out, kl_loss, aux_loss, micro_total

        step_stats = self.step_manager.step()
        layer_grad_norms = dict(step_stats.get("layer_grad_norms", {}))

        val_kl_after: Optional[float] = None
        rolled_back = False
        updated = True
        reason = "ok"

        if val_input_ids is not None and val_kl_before is not None and snapshot is not None:
            val_kl_after = self.evaluate_sparse_vs_dense_kl(
                val_input_ids,
                attention_mask=val_attention_mask,
                loss_mask=val_loss_mask,
                sparse_req_depth=r_depth,
            )
            if (
                math.isnan(val_kl_after)
                or math.isinf(val_kl_after)
                or val_kl_after > (val_kl_before + float(max_val_regression))
            ):
                self.step_manager.restore_state(snapshot)
                rolled_back = True
                updated = False
                reason = (
                    f"val_kl_regression_rollback({val_kl_after:.6f}>"
                    f"{val_kl_before:.6f}+{float(max_val_regression):.6f})"
                )

        receipt = SparseCoAdaptReceipt(
            updated=updated,
            rolled_back=rolled_back,
            sparse_req_depth=r_depth,
            distill_mode=self.distill_mode,
            joint_router=self.joint_router,
            kl_loss=kl_total_val,
            aux_loss=aux_total_val,
            total_loss=total_loss_val,
            val_kl_before=val_kl_before,
            val_kl_after=val_kl_after,
            max_stiefel_error=self.step_manager.max_stiefel_error(),
            grad_norm=float(step_stats["grad_norm"]),
            reason=reason,
            layer_grad_norms=layer_grad_norms,
        )
        self.history.append(receipt)
        return receipt

    def co_adapt(
        self,
        batches: Iterable[Union[torch.Tensor, Mapping[str, torch.Tensor]]],
        *,
        num_steps: Optional[int] = None,
        sparse_req_depth: Optional[int] = None,
        val_input_ids: Optional[torch.Tensor] = None,
        val_attention_mask: Optional[torch.Tensor] = None,
        val_loss_mask: Optional[torch.Tensor] = None,
        max_val_regression: float = 1e-4,
        grad_accum_steps: int = 1,
    ) -> List[SparseCoAdaptReceipt]:
        """
        Runs a multi-step sparse co-adaptation distillation loop over `batches`.

        Each batch may be a raw `input_ids` tensor or a mapping containing `"input_ids"` plus
        optional `"attention_mask"` and `"loss_mask"` (for answer-span-focused distillation).

        When `grad_accum_steps > 1`, accumulates gradients across `grad_accum_steps`
        micro-batches (calling `.backward()` per micro-batch) before each optimizer step,
        enabling long-context (4096-token) distillation without OOM.
        """
        grad_accum = int(grad_accum_steps)
        if grad_accum < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}.")

        receipts: List[SparseCoAdaptReceipt] = []
        batch_list = list(batches)
        if not batch_list:
            return receipts

        def _unpack(
            item: Union[torch.Tensor, Mapping[str, torch.Tensor]]
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
            if isinstance(item, Mapping):
                return item["input_ids"], item.get("attention_mask", None), item.get("loss_mask", None)
            return item, None, None

        if grad_accum == 1:
            total = len(batch_list) if num_steps is None else int(num_steps)
            for step_idx in range(total):
                ids, mask, lmask = _unpack(batch_list[step_idx % len(batch_list)])
                receipt = self.distill_step(
                    ids,
                    attention_mask=mask,
                    loss_mask=lmask,
                    sparse_req_depth=sparse_req_depth,
                    val_input_ids=val_input_ids,
                    val_attention_mask=val_attention_mask,
                    val_loss_mask=val_loss_mask,
                    max_val_regression=max_val_regression,
                )
                receipts.append(receipt)
            return receipts

        if num_steps is None:
            for start in range(0, len(batch_list), grad_accum):
                chunk = [_unpack(item) for item in batch_list[start : start + grad_accum]]
                receipt = self._distill_accum_step(
                    chunk,
                    sparse_req_depth=sparse_req_depth,
                    val_input_ids=val_input_ids,
                    val_attention_mask=val_attention_mask,
                    val_loss_mask=val_loss_mask,
                    max_val_regression=max_val_regression,
                )
                receipts.append(receipt)
        else:
            total = int(num_steps)
            for step_idx in range(total):
                chunk = [
                    _unpack(batch_list[(step_idx * grad_accum + k) % len(batch_list)])
                    for k in range(grad_accum)
                ]
                receipt = self._distill_accum_step(
                    chunk,
                    sparse_req_depth=sparse_req_depth,
                    val_input_ids=val_input_ids,
                    val_attention_mask=val_attention_mask,
                    val_loss_mask=val_loss_mask,
                    max_val_regression=max_val_regression,
                )
                receipts.append(receipt)
        return receipts


__all__ = [
    "GLOBAL_LAYER_INDICES",
    "StiefelLoRAConfig",
    "StiefelLoRALinear",
    "retract_row_stiefel",
    "row_stiefel_orthogonality_error",
    "inject_stiefel_lora",
    "remove_stiefel_lora",
    "iter_stiefel_lora_modules",
    "get_stiefel_lora_report",
    "adapters_enabled",
    "surgical_depth_override",
    "extract_stiefel_lora_state_dict",
    "save_stiefel_lora_adapter",
    "load_stiefel_lora_adapter",
    "estimate_adapter_footprint",
    "StiefelLoRAStepManager",
    "CandidateCompletion",
    "ScoredCandidate",
    "AutoTuneStepReceipt",
    "VerifierGatedAutoTuner",
    "build_answer_focused_loss_mask",
    "SparseCoAdaptReceipt",
    "SparseCoAdaptationTuner",
]
