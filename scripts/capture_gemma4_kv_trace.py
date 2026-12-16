#!/usr/bin/env python3
"""
Frozen-KV-Trace Capture Utility for Google Gemma 4 31B (`google/gemma-4-31B-it`).
Part of Project DarkSnail (CC0-1.0 Public Domain).

Produces versioned, SHA-256-verified `.safetensors` + `manifest.json` Frozen-KV-Trace
bundles (`schema_version = "darksnail.frozen_kv_trace.v1"`) consumable offline on local CPU
or in-process on Colab GPU by `scripts/benchmark_sparse_attention_baselines.py`.

Modes:
1. In-process Colab / Python API (`capture_gemma4_live_traces(model, tokenizer, output_dir, ...)`):
   Piggybacks directly on an already-loaded (and optionally `SurgicalGemma4Attention`-patched)
   `google/gemma-4-31B-it` model with ZERO duplicate 62 GB weight reload. Temporarily forces
   exact dense mode inside a `try/finally` block, restores every original surgical config flag
   and cache state afterward, captures real Banal NIAH (with exact `needle_spans`) and held-out
   QASPER global-layer traces via strictly non-invasive hooks, moves tensors to CPU immediately
   per prompt, and frees CUDA cache to prevent OOMs.
2. `--synthetic-gemma4` (Local CPU, zero external weights):
   Generates deterministic Gemma-4-31B global-layer geometry traces (`H_q=32, H_kv=4, D=512,
   25% p-RoPE, k_eq_v=True, scale=1.0`) for requested layers and needle configurations.
3. `--model-id google/gemma-4-31B-it` (Standalone CLI live HF capture):
   Loads a HuggingFace model and captures real global-layer traces via the same hook engine.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from darksnail.external_sparse_baselines import (
    FROZEN_KV_TRACE_SCHEMA_VERSION,
    dense_attention_weights_and_lse,
    generate_synthetic_gemma4_trace,
    load_frozen_kv_trace,
    save_frozen_kv_trace,
)
from darksnail.gemma4 import (
    GEMMA4_31B_SPEC,
    GLOBAL_LAYER_INDICES,
    apply_gemma4_prope,
    build_gemma4_prope_cache,
    discover_gemma4_decoder_layers,
)

_MISSING = object()
_SURGICAL_DENSE_OVERRIDE_KEYS: Tuple[str, ...] = (
    "surgical_req_depth",
    "surgical_darksnail_mode",
    "surgical_mask_override",
    "surgical_window_size",
    "surgical_collect_stats",
    "surgical_enable_global_hook",
    "use_cache",
)


def _iter_model_configs(model: nn.Module) -> List[Any]:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return []
    tcfg = getattr(cfg, "text_config", cfg)
    return [cfg] if tcfg is cfg else [cfg, tcfg]


def _clear_surgical_transient_caches(model: nn.Module) -> None:
    if hasattr(model, "_surgical_route_cache") and isinstance(model._surgical_route_cache, dict):
        model._surgical_route_cache.clear()
    try:
        layers = discover_gemma4_decoder_layers(model)
    except Exception:
        layers = []
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        for attr in (
            "_darksnail_shield_tokens",
            "_darksnail_token_salience",
            "_cached_assignments",
            "_cached_block_assignments",
            "_cached_branch_id",
            "_cached_block_branch_id",
            "_cached_branch_r",
            "_cached_q_blk",
            "_cached_k_blk",
            "_cached_k_blk_nope",
        ):
            if hasattr(attn, attr):
                setattr(attn, attr, None)


@contextmanager
def temporary_dense_mode(model: nn.Module) -> Iterator[None]:
    """
    Temporarily forces exact dense attention (`surgical_req_depth=0`, `surgical_darksnail_mode=False`,
    `surgical_mask_override=None`, `surgical_enable_global_hook=False`, `use_cache=True`) across
    `model.config` and `model.config.text_config`, guaranteeing exact restoration of every config
    attribute (including deleting attributes that did not originally exist) in `finally`.
    """
    cfgs = _iter_model_configs(model)
    saved: List[Tuple[Any, Dict[str, Any]]] = []
    for cfg in cfgs:
        snap = {k: getattr(cfg, k, _MISSING) for k in _SURGICAL_DENSE_OVERRIDE_KEYS}
        saved.append((cfg, snap))
        cfg.surgical_req_depth = 0
        cfg.surgical_darksnail_mode = False
        cfg.surgical_mask_override = None
        cfg.surgical_window_size = None
        cfg.surgical_collect_stats = False
        cfg.surgical_enable_global_hook = False
        cfg.use_cache = True
    _clear_surgical_transient_caches(model)
    try:
        yield
    finally:
        for cfg, snap in saved:
            for k, old_val in snap.items():
                if old_val is _MISSING:
                    if hasattr(cfg, k):
                        try:
                            delattr(cfg, k)
                        except Exception:
                            pass
                else:
                    setattr(cfg, k, old_val)
        _clear_surgical_transient_caches(model)


class NonInvasiveGemma4GlobalTraceHook:
    """
    Strictly non-invasive forward pre-hook compatible with BOTH:
      1. Patched `darksnail.gemma4.SurgicalGemma4Attention` (as created by Cell 1.1 of
         `darksnail_dec2026_research_colab.ipynb`), AND
      2. Raw HuggingFace `Gemma4Attention` / `Gemma3Attention` / Llama-style `self_attn`.

    Captures exact post-p-RoPE `(q, k, v)` + pre-`k_norm` `k_raw_log_norm` + `w_o_value_norms`
    on prefill (`seq_len > 1`) and `q_dec` on the subsequent single-token decode (`seq_len == 1`),
    moving tensors immediately to CPU without altering model outputs or editing `gemma4.py`.
    """

    def __init__(
        self,
        attn_module: nn.Module,
        layer_idx: int,
        *,
        sm_scale: Optional[float] = None,
        partial_rotary_factor: Optional[float] = None,
        rope_theta: float = 1_000_000.0,
        prope_layout: Optional[str] = None,
        store_dtype: Optional[torch.dtype] = None,
    ) -> None:
        self.attn = attn_module
        self.layer_idx = int(layer_idx)
        # Auto-discover exact SurgicalGemma4Attention / HF Gemma4Attention parameters when omitted
        if sm_scale is None:
            raw_scale = getattr(attn_module, "scale", getattr(attn_module, "scaling", 1.0))
            self.sm_scale = float(raw_scale)
        else:
            self.sm_scale = float(sm_scale)
        if partial_rotary_factor is None:
            cfg = getattr(attn_module, "config", None)
            self.partial_rotary_factor = float(
                getattr(
                    attn_module,
                    "p_rope_ratio",
                    getattr(cfg, "partial_rotary_factor", GEMMA4_31B_SPEC.partial_rotary_factor),
                )
            )
        else:
            self.partial_rotary_factor = float(partial_rotary_factor)
        self.rope_theta = float(rope_theta)
        self.prope_layout = str(
            prope_layout if prope_layout is not None else getattr(attn_module, "prope_layout", "hf_split_half")
        )
        self.store_dtype = store_dtype
        self.prefill_capture: Optional[Dict[str, torch.Tensor]] = None
        self.decode_capture: Optional[Dict[str, torch.Tensor]] = None
        self._handle: Optional[Any] = None

    def reset(self) -> None:
        self.prefill_capture = None
        self.decode_capture = None

    def attach(self) -> "NonInvasiveGemma4GlobalTraceHook":
        self._handle = self.attn.register_forward_pre_hook(self._pre_hook, with_kwargs=True)
        return self

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    @staticmethod
    def _safe_attr(obj: Any, name: str, default: Any = None) -> Any:
        if obj is None:
            return default
        try:
            val = getattr(obj, name, default)
            return default if val is None else val
        except Exception:
            return default

    @classmethod
    def _infer_head_counts(cls, attn: nn.Module, head_dim: int) -> Tuple[int, int]:
        h_q: Optional[int] = None
        h_kv: Optional[int] = None
        if hasattr(attn, "q_proj") and hasattr(attn.q_proj, "out_features"):
            h_q = int(attn.q_proj.out_features) // max(1, head_dim)
        if hasattr(attn, "k_proj") and hasattr(attn.k_proj, "out_features"):
            h_kv = int(attn.k_proj.out_features) // max(1, head_dim)

        cfg = getattr(attn, "config", None)
        if h_q is None:
            val_q = cls._safe_attr(attn, "num_heads", None)
            if val_q is None:
                val_q = cls._safe_attr(cfg, "num_attention_heads", 32)
            h_q = int(val_q)
        if h_kv is None:
            val_kv = cls._safe_attr(attn, "num_key_value_heads", None)
            if val_kv is None:
                val_kv = cls._safe_attr(cfg, "num_global_key_value_heads", None)
            if val_kv is None:
                val_kv = cls._safe_attr(cfg, "num_key_value_heads", 4)
            h_kv = int(val_kv)
        return h_q, h_kv

    @staticmethod
    def _compute_wo_value_norms_low_mem(
        o_proj: Any, v: torch.Tensor, h_q: int, h_kv: int, head_dim: int
    ) -> Optional[torch.Tensor]:
        """
        Computes `||W_o_group v_j||_2` using the `(D, D)` Gram matrix `W_sub^T @ W_sub`
        (only ~1 MB at D=512, zero `(B, S, d_model)` peak VRAM allocation). Safely skips
        packed 4-bit `Params4bit` weights where `weight.shape` is flattened.
        """
        if o_proj is None or not hasattr(o_proj, "weight"):
            return None
        w = getattr(o_proj, "weight", None)
        if not isinstance(w, torch.Tensor) or w.dim() != 2 or w.shape[1] != h_q * head_dim:
            return None
        if w.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            return None
        try:
            w_3d = w.detach().float().view(w.shape[0], h_q, head_dim)
            g = max(1, h_q // h_kv)
            v_f = v.detach().float()
            norms_list: List[torch.Tensor] = []
            for hk in range(h_kv):
                w_sub = w_3d[:, hk * g : (hk + 1) * g, :].mean(dim=1)  # (d_model, D)
                gram = torch.matmul(w_sub.transpose(0, 1), w_sub)  # (D, D)
                v_h = v_f[:, hk]  # (B, S, D)
                quad = (torch.matmul(v_h, gram) * v_h).sum(dim=-1).clamp(min=0.0)
                norms_list.append(torch.sqrt(quad))
            return torch.stack(norms_list, dim=1)  # (B, H_kv, S)
        except Exception:
            return None

    def _to_cpu_store(self, t: torch.Tensor) -> torch.Tensor:
        out = t.detach()
        if self.store_dtype is not None:
            out = out.to(dtype=self.store_dtype)
        return out.cpu().contiguous()

    @torch.no_grad()
    def _pre_hook(self, module: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        hidden_states = kwargs.get("hidden_states", args[0] if args else None)
        if hidden_states is None or not isinstance(hidden_states, torch.Tensor):
            return
        if hidden_states.dim() != 3:
            return
        B, S, _ = hidden_states.shape
        head_dim = int(getattr(module, "head_dim", GEMMA4_31B_SPEC.head_dim_global))
        h_q, h_kv = self._infer_head_counts(module, head_dim)

        q_raw = module.q_proj(hidden_states).view(B, S, h_q, head_dim)
        q_norm = getattr(module, "q_norm", None)
        q = q_norm(q_raw) if q_norm is not None else q_raw
        q = q.transpose(1, 2)  # (B, H_q, S, D)

        pos_emb = kwargs.get("position_embeddings", None)
        position_ids = kwargs.get("position_ids", None)
        past_key_value = kwargs.get("past_key_value", kwargs.get("past_key_values", None))
        shared_kv_states = kwargs.get("shared_kv_states", None)

        past_len = 0
        if self.prefill_capture is not None and S == 1:
            past_len = int(self.prefill_capture["k"].shape[-2])
        elif past_key_value is not None and hasattr(past_key_value, "get_seq_length"):
            try:
                past_len = int(past_key_value.get_seq_length(self.layer_idx))
            except TypeError:
                past_len = int(past_key_value.get_seq_length())

        if pos_emb is not None and isinstance(pos_emb, (tuple, list)) and len(pos_emb) == 2:
            cos, sin = pos_emb[0], pos_emb[1]
            q_rope = apply_gemma4_prope(q, cos, sin, layout=self.prope_layout)
            cos_t = sin_t = None
        else:
            cos_t, sin_t = build_gemma4_prope_cache(
                max(past_len + S, 1),
                head_dim=head_dim,
                theta=self.rope_theta,
                partial_rotary_factor=self.partial_rotary_factor,
                device=hidden_states.device,
                layout=self.prope_layout,
            )
            q_rope = apply_gemma4_prope(
                q, cos_t, sin_t, layout=self.prope_layout, position_ids=position_ids, position_offset=past_len
            )

        if S > 1 and self.prefill_capture is None:
            # Handle both standard Global layers and optional Gemma 4 KV-shared layers
            is_shared_layer = bool(getattr(module, "is_kv_shared_layer", False))
            kv_shared_idx = getattr(module, "kv_shared_layer_index", None)
            layer_type = getattr(module, "layer_type", None)
            shared_pair: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
            if is_shared_layer and past_key_value is not None and hasattr(past_key_value, "shared_layers"):
                shared_pair = getattr(past_key_value, "shared_layers", {}).get(kv_shared_idx)
            elif is_shared_layer and isinstance(shared_kv_states, dict) and layer_type in shared_kv_states:
                shared_pair = shared_kv_states[layer_type]

            k_raw_log_norm: Optional[torch.Tensor] = None
            if shared_pair is not None:
                k_rope, v = shared_pair[0], shared_pair[1]
            else:
                k_raw = module.k_proj(hidden_states).view(B, S, h_kv, head_dim)
                k_raw_log_norm = torch.log1p(
                    torch.linalg.vector_norm(k_raw.detach().float(), ord=2, dim=-1)
                ).transpose(1, 2)  # (B, H_kv, S)

                v_proj = getattr(module, "v_proj", None)
                v_raw = v_proj(hidden_states).view(B, S, h_kv, head_dim) if v_proj is not None else k_raw
                k_norm = getattr(module, "k_norm", None)
                v_norm = getattr(module, "v_norm", None)
                k = (k_norm(k_raw) if k_norm is not None else k_raw).transpose(1, 2)
                v = (v_norm(v_raw) if v_norm is not None else v_raw).transpose(1, 2)

                if pos_emb is not None and isinstance(pos_emb, (tuple, list)) and len(pos_emb) == 2:
                    k_rope = apply_gemma4_prope(k, pos_emb[0], pos_emb[1], layout=self.prope_layout)
                else:
                    assert cos_t is not None and sin_t is not None
                    k_rope = apply_gemma4_prope(
                        k, cos_t, sin_t, layout=self.prope_layout, position_ids=position_ids, position_offset=0
                    )

            w_o_value_norms = self._compute_wo_value_norms_low_mem(
                getattr(module, "o_proj", None), v, h_q, h_kv, head_dim
            )
            pos_ids_out = (
                position_ids.detach().cpu().to(torch.int64).contiguous()
                if isinstance(position_ids, torch.Tensor)
                else torch.arange(S, dtype=torch.int64).unsqueeze(0)
            )
            cap: Dict[str, torch.Tensor] = {
                "q": self._to_cpu_store(q_rope),
                "k": self._to_cpu_store(k_rope),
                "v": self._to_cpu_store(v),
                "position_ids": pos_ids_out,
            }
            if k_raw_log_norm is not None:
                cap["k_raw_log_norm"] = k_raw_log_norm.detach().cpu().float().contiguous()
            if w_o_value_norms is not None:
                cap["w_o_value_norms"] = w_o_value_norms.detach().cpu().float().contiguous()
            self.prefill_capture = cap

        elif S == 1 and self.prefill_capture is not None and self.decode_capture is None:
            self.decode_capture = {"q_dec": self._to_cpu_store(q_rope)}


def _resolve_model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _infer_model_attention_params(model: nn.Module, model_id: str) -> Tuple[float, float, float, bool]:
    _safe = NonInvasiveGemma4GlobalTraceHook._safe_attr
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    mtype = str(_safe(text_cfg, "model_type", "")).lower()
    k_eq_v = bool(_safe(text_cfg, "attention_k_eq_v", "gemma-4" in model_id.lower()))
    if mtype == "gemma4_text" or k_eq_v:
        sm_scale = 1.0
    else:
        q_scalar = _safe(text_cfg, "query_pre_attn_scalar", None)
        hd_val = _safe(text_cfg, "global_head_dim", None)
        if hd_val is None:
            hd_val = _safe(text_cfg, "head_dim", 128)
        hd = int(hd_val)
        sm_scale = float(q_scalar) ** -0.5 if q_scalar is not None and float(q_scalar) > 1.0 else (1.0 / (hd ** 0.5))
    p_rope = float(
        _safe(text_cfg, "partial_rotary_factor", 0.25 if ("gemma-4" in model_id.lower() or k_eq_v) else 1.0)
    )
    rope_theta = float(_safe(text_cfg, "rope_theta", GEMMA4_31B_SPEC.rope_theta_global))
    return sm_scale, p_rope, rope_theta, k_eq_v


def capture_gemma4_live_traces(
    model: nn.Module,
    tokenizer: Any,
    output_dir: Union[str, Path],
    *,
    layer_indices: Sequence[int] = (5, 29, 41, 59),
    niah_depths: Sequence[float] = (0.15, 0.35, 0.60, 0.85),
    niah_len: int = 2048,
    niah_needle_type: str = "banal",
    qasper_items: Optional[Sequence[Dict[str, Any]]] = None,
    num_qasper: int = 4,
    qasper_max_ctx: int = 2048,
    qasper_prompt_style: str = "legacy",
    model_id: str = "google/gemma-4-31B-it",
    route_block: int = 128,
    store_dtype: Optional[str] = None,
    compute_dense_reference: bool = True,
) -> Dict[str, Any]:
    """
    In-process Frozen-KV-Trace capture piggybacking on an already-loaded (and optionally
    `SurgicalGemma4Attention`-patched) Gemma 4 model with ZERO duplicate weight reload.

    Guarantees:
    - Temporarily forces exact dense mode (`surgical_req_depth=0`, `surgical_darksnail_mode=False`,
      `surgical_mask_override=None`, `surgical_enable_global_hook=False`, `use_cache=True`) inside
      `temporary_dense_mode(model)` and restores every original config attribute in `finally`.
    - Detaches all forward hooks unconditionally in `finally`.
    - Runs under `torch.no_grad()`, immediately offloads captured tensors to CPU per prompt,
      and calls `torch.cuda.empty_cache()` when CUDA is available (using `no_grad` rather than
      `inference_mode` so cached `_rope_cache` buffers remain autograd-safe for subsequent cells).
    - Writes SHA-256-verified `darksnail.frozen_kv_trace.v1` bundles (`tensors.safetensors` +
      `manifest.json`) and `trace_index.json` with ZERO local filesystem path leaks.

    Tip: Pass `layer_indices=GLOBAL_LAYER_INDICES` (`(5, 11, 17, 23, 29, 35, 41, 47, 53, 59)`)
    to capture all 10 Global layers instead of the default 4-layer subset `(5, 29, 41, 59)`.
    """
    from darksnail.longbench import NEEDLE_CONFIGS, build_niah_context, build_qasper_prompt_ids

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    decoder_layers = discover_gemma4_decoder_layers(model)
    target_layers = [int(i) for i in layer_indices if 0 <= int(i) < len(decoder_layers)]
    if not target_layers:
        raise ValueError(
            f"No requested layer_indices {list(layer_indices)} found in model with {len(decoder_layers)} layers."
        )

    dtype_lut = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    resolved_store_dtype = dtype_lut[store_dtype] if store_dtype in dtype_lut else None
    sm_scale_default, p_rope_default, rope_theta_default, k_eq_v_default = _infer_model_attention_params(
        model, model_id
    )
    first_dev = _resolve_model_device(model)

    # Build prompt worklist: Banal NIAH (exact needle_spans) + optional held-out QASPER items
    prompt_specs: List[Dict[str, Any]] = []
    if niah_depths and int(niah_len) > 0:
        cfg_n = NEEDLE_CONFIGS.get(niah_needle_type, NEEDLE_CONFIGS["banal"])
        needle_ids = tokenizer.encode(f" {cfg_n['needle_key']} ", add_special_tokens=False)
        for depth in niah_depths:
            d_f = float(depth)
            ids_n, ans_target, insert_idx = build_niah_context(
                tokenizer,
                target_len=int(niah_len),
                needle_depth_ratio=d_f,
                needle_type=niah_needle_type,
            )
            depth_tag = f"d{int(round(d_f * 100)):02d}"
            prompt_specs.append(
                {
                    "tag": f"niah_{niah_needle_type}_{depth_tag}_S{int(ids_n.shape[-1])}",
                    "task": f"live_niah_{niah_needle_type}_{depth_tag}",
                    "input_ids": ids_n,
                    "needle_spans": [[int(insert_idx), int(insert_idx + len(needle_ids))]],
                    "answer_target": str(ans_target),
                }
            )

    if qasper_items and int(num_qasper) > 0:
        for q_i, sample in enumerate(list(qasper_items)[: int(num_qasper)]):
            ids_q, truncated = build_qasper_prompt_ids(
                tokenizer,
                sample,
                max_ctx=int(qasper_max_ctx),
                prompt_style=str(qasper_prompt_style),
                enable_thinking=False,
            )
            prompt_specs.append(
                {
                    "tag": f"qasper_idx{q_i:02d}_S{int(ids_q.shape[-1])}",
                    "task": f"live_qasper_{qasper_prompt_style}_idx{q_i:02d}",
                    "input_ids": ids_q,
                    "needle_spans": [],
                    "truncated": bool(truncated),
                }
            )

    if not prompt_specs:
        raise ValueError("capture_gemma4_live_traces received zero prompts (both niah_depths and qasper_items empty).")

    hooks: List[NonInvasiveGemma4GlobalTraceHook] = []
    manifests: List[Dict[str, Any]] = []
    was_training = bool(model.training)
    model.eval()

    try:
        with temporary_dense_mode(model):
            for l_idx in target_layers:
                attn_mod = getattr(decoder_layers[l_idx], "self_attn", None)
                if attn_mod is None:
                    continue
                hooks.append(
                    NonInvasiveGemma4GlobalTraceHook(
                        attn_mod,
                        layer_idx=l_idx,
                        sm_scale=getattr(attn_mod, "scale", sm_scale_default),
                        partial_rotary_factor=getattr(attn_mod, "p_rope_ratio", p_rope_default),
                        rope_theta=rope_theta_default,
                        store_dtype=resolved_store_dtype,
                    ).attach()
                )

            with torch.no_grad():
                for spec in prompt_specs:
                    for h in hooks:
                        h.reset()

                    input_ids = spec["input_ids"].to(first_dev)
                    out_prefill = model(input_ids=input_ids, use_cache=True)
                    pkv = getattr(out_prefill, "past_key_values", None)
                    logits = getattr(out_prefill, "logits", None)
                    if pkv is not None and logits is not None and isinstance(logits, torch.Tensor):
                        next_tok = logits[:, -1:, :].argmax(dim=-1)
                        _ = model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
                        del next_tok
                    del out_prefill, pkv, logits, input_ids
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    for h in hooks:
                        if h.prefill_capture is None:
                            continue
                        tensors = dict(h.prefill_capture)
                        q = tensors["q"]
                        k = tensors["k"]
                        v = tensors["v"]
                        q_dec = (
                            h.decode_capture["q_dec"]
                            if h.decode_capture is not None
                            else q[:, :, -1:, :].contiguous()
                        )
                        tensors["q_dec"] = q_dec

                        if compute_dense_reference:
                            dense_out, _, dense_lse = dense_attention_weights_and_lse(
                                q, k, v, sm_scale=h.sm_scale, is_causal=True
                            )
                            dec_out, _, dec_lse = dense_attention_weights_and_lse(
                                q_dec, k, v, sm_scale=h.sm_scale, is_causal=False
                            )
                            tensors["dense_out_fp32"] = dense_out.cpu().float().contiguous()
                            tensors["dense_lse_fp32"] = dense_lse.cpu().float().contiguous()
                            tensors["dense_dec_out_fp32"] = dec_out.cpu().float().contiguous()
                            tensors["dense_dec_lse_fp32"] = dec_lse.cpu().float().contiguous()

                        head_dim = int(q.shape[-1])
                        d_rope = int(round(head_dim * float(h.partial_rotary_factor)))
                        meta: Dict[str, Any] = {
                            "source_mode": "live_gemma4_in_process",
                            "model_id": str(model_id),
                            "layer_idx": int(h.layer_idx),
                            "seq_len": int(q.shape[-2]),
                            "num_heads": int(q.shape[1]),
                            "num_kv_heads": int(k.shape[1]),
                            "head_dim": head_dim,
                            "d_rope": d_rope,
                            "d_nope": head_dim - d_rope,
                            "partial_rotary_factor": float(h.partial_rotary_factor),
                            "rope_theta": float(h.rope_theta),
                            "prope_layout": str(h.prope_layout),
                            "attention_k_eq_v": bool(
                                getattr(h.attn, "k_eq_v", getattr(h.attn, "v_proj", None) is None or k_eq_v_default)
                            ),
                            "sm_scale": float(h.sm_scale),
                            "route_block": int(route_block),
                            "task": str(spec["task"]),
                            "needle_spans": list(spec.get("needle_spans", [])),
                        }
                        if "truncated" in spec:
                            meta["truncated"] = bool(spec["truncated"])

                        sub_name = f"{spec['tag']}_layer_{h.layer_idx:02d}"
                        manifest = save_frozen_kv_trace(out_dir / sub_name, tensors, meta)
                        manifests.append(
                            {
                                "subdir": sub_name,
                                "task": str(spec["task"]),
                                "layer_idx": int(h.layer_idx),
                                "seq_len": int(q.shape[-2]),
                                "needle_spans": list(spec.get("needle_spans", [])),
                                "tensors_sha256": manifest["tensors_sha256"],
                                "schema_version": manifest["schema_version"],
                            }
                        )
                        h.reset()
                        del tensors
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
    finally:
        for h in hooks:
            h.detach()
        if was_training:
            model.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    index_payload: Dict[str, Any] = {
        "schema_version": FROZEN_KV_TRACE_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_mode": "live_gemma4_in_process",
        "model_id": str(model_id),
        "layer_indices": [int(i) for i in target_layers],
        "trace_count": len(manifests),
        "traces": manifests,
    }
    (out_dir / "trace_index.json").write_text(
        json.dumps(index_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return index_payload


def capture_synthetic_traces(
    output_dir: Path,
    *,
    layers: Sequence[int] = (5, 29, 59),
    seq_len: int = 1024,
    num_needles: int = 1,
    needle_len: int = 4,
    seed: int = 20261209,
    route_block: int = 128,
) -> Dict[str, Any]:
    """Generates and persists SHA-256-verified synthetic Gemma-4-geometry traces on local CPU."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifests: List[Dict[str, Any]] = []
    for idx, layer_idx in enumerate(layers):
        tensors, meta = generate_synthetic_gemma4_trace(
            seq_len=int(seq_len),
            layer_idx=int(layer_idx),
            seed=int(seed) + idx * 1009,
            num_needles=int(num_needles),
            needle_len=int(needle_len),
            route_block=int(route_block),
            compute_dense_reference=True,
        )
        sub_name = f"layer_{int(layer_idx):02d}_S{int(seq_len)}_{int(num_needles)}needle"
        manifest = save_frozen_kv_trace(output_dir / sub_name, tensors, meta)
        # Immediate roundtrip SHA-256 check
        load_frozen_kv_trace(output_dir / sub_name, verify_sha256=True)
        manifests.append(
            {
                "subdir": sub_name,
                "layer_idx": int(layer_idx),
                "seq_len": int(seq_len),
                "tensors_sha256": manifest["tensors_sha256"],
                "schema_version": manifest["schema_version"],
            }
        )

    index_payload = {
        "schema_version": FROZEN_KV_TRACE_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_mode": "synthetic_gemma4",
        "trace_count": len(manifests),
        "traces": manifests,
    }
    (output_dir / "trace_index.json").write_text(
        json.dumps(index_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return index_payload


def capture_live_hf_traces(
    output_dir: Path,
    *,
    model_id: str = "google/gemma-4-31B-it",
    prompt: str = "Explain how proportional RoPE separates positional and semantic channels in long-context attention.",
    layers: Sequence[int] = GLOBAL_LAYER_INDICES,
    device_map: str = "auto",
    dtype_str: str = "bfloat16",
    max_seq_len: int = 4096,
    route_block: int = 128,
) -> Dict[str, Any]:
    """
    Standalone CLI helper: loads a HuggingFace model (e.g. `google/gemma-4-31B-it` on Colab GPU,
    or tiny CPU proxy like `Qwen/Qwen3-0.6B` / `google/gemma-3-270m-it`) and captures global-layer
    Frozen-KV-Trace bundles via strictly non-invasive forward hooks.
    """
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Live HuggingFace trace capture requires `transformers` (e.g. `transformers>=5.5.0` for Gemma 4). "
            "On local CPU without HF weights, run with `--synthetic-gemma4`."
        ) from exc

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype_str, torch.bfloat16)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map=device_map,
    )
    model.eval()

    decoder_layers = discover_gemma4_decoder_layers(model)
    target_layers = [int(i) for i in layers if 0 <= int(i) < len(decoder_layers)]
    if not target_layers:
        raise ValueError(f"No requested layers {list(layers)} found in model with {len(decoder_layers)} layers.")

    sm_scale, p_rope, rope_theta, k_eq_v = _infer_model_attention_params(model, model_id)
    hooks: List[NonInvasiveGemma4GlobalTraceHook] = []
    for l_idx in target_layers:
        attn_mod = getattr(decoder_layers[l_idx], "self_attn", None)
        if attn_mod is None:
            continue
        hooks.append(
            NonInvasiveGemma4GlobalTraceHook(
                attn_mod,
                layer_idx=l_idx,
                sm_scale=sm_scale,
                partial_rotary_factor=p_rope,
                rope_theta=rope_theta,
                store_dtype=torch.float32,
            ).attach()
        )

    try:
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=int(max_seq_len))
        first_param_dev = _resolve_model_device(model)
        input_ids = enc["input_ids"].to(first_param_dev)
        with torch.no_grad():
            out_prefill = model(input_ids=input_ids, use_cache=True)
            next_tok = out_prefill.logits[:, -1:, :].argmax(dim=-1)
            _ = model(input_ids=next_tok, past_key_values=out_prefill.past_key_values, use_cache=True)
    finally:
        for h in hooks:
            h.detach()

    output_dir.mkdir(parents=True, exist_ok=True)
    manifests: List[Dict[str, Any]] = []
    for h in hooks:
        if h.prefill_capture is None:
            continue
        tensors = dict(h.prefill_capture)
        q, k, v = tensors["q"], tensors["k"], tensors["v"]
        dense_out, _, dense_lse = dense_attention_weights_and_lse(q, k, v, sm_scale=h.sm_scale, is_causal=True)
        tensors["dense_out_fp32"] = dense_out.contiguous()
        tensors["dense_lse_fp32"] = dense_lse.contiguous()
        if h.decode_capture is not None:
            q_dec = h.decode_capture["q_dec"]
            tensors["q_dec"] = q_dec
            dec_out, _, dec_lse = dense_attention_weights_and_lse(q_dec, k, v, sm_scale=h.sm_scale, is_causal=False)
            tensors["dense_dec_out_fp32"] = dec_out.contiguous()
            tensors["dense_dec_lse_fp32"] = dec_lse.contiguous()

        meta = {
            "source_mode": "live_hf_hook",
            "model_id": model_id,
            "layer_idx": int(h.layer_idx),
            "seq_len": int(q.shape[-2]),
            "num_heads": int(q.shape[1]),
            "num_kv_heads": int(k.shape[1]),
            "head_dim": int(q.shape[-1]),
            "partial_rotary_factor": float(h.partial_rotary_factor),
            "rope_theta": float(h.rope_theta),
            "prope_layout": h.prope_layout,
            "attention_k_eq_v": bool(k_eq_v),
            "sm_scale": float(h.sm_scale),
            "route_block": int(route_block),
            "task": "live_hf_prompt_capture",
            "needle_spans": [],
        }
        sub_name = f"layer_{h.layer_idx:02d}_S{int(q.shape[-2])}"
        manifest = save_frozen_kv_trace(output_dir / sub_name, tensors, meta)
        manifests.append(
            {
                "subdir": sub_name,
                "layer_idx": int(h.layer_idx),
                "seq_len": int(q.shape[-2]),
                "tensors_sha256": manifest["tensors_sha256"],
                "schema_version": manifest["schema_version"],
            }
        )

    index_payload = {
        "schema_version": FROZEN_KV_TRACE_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_mode": "live_hf_hook",
        "model_id": model_id,
        "trace_count": len(manifests),
        "traces": manifests,
    }
    (output_dir / "trace_index.json").write_text(
        json.dumps(index_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return index_payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Capture Frozen-KV-Trace bundles for Project DarkSnail.")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to write Frozen-KV-Trace bundle.")
    parser.add_argument(
        "--synthetic-gemma4",
        action="store_true",
        help="Generate deterministic Gemma-4-31B global-layer geometry traces locally on CPU.",
    )
    parser.add_argument("--model-id", type=str, default="google/gemma-4-31B-it", help="HF model ID for live capture.")
    parser.add_argument("--prompt", type=str, default="Explain proportional RoPE in long-context attention.")
    parser.add_argument("--layers", type=str, default="5,29,41,59", help="Comma-separated global layer indices.")
    parser.add_argument("--seq-len", type=int, default=1024, help="Sequence length (synthetic mode) or max_seq_len.")
    parser.add_argument("--num-needles", type=int, default=1, help="Number of planted interior needles (synthetic mode).")
    parser.add_argument("--needle-len", type=int, default=4, help="Token length of each needle (synthetic mode).")
    parser.add_argument("--seed", type=int, default=20261209, help="Deterministic RNG seed (synthetic mode).")
    parser.add_argument("--route-block", type=int, default=128, help="Route block size metadata.")
    parser.add_argument("--device-map", type=str, default="auto", help="HF device_map (live mode).")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float16", "float32"))
    args = parser.parse_args(argv)

    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    out_dir = Path(args.output_dir)

    if args.synthetic_gemma4:
        summary = capture_synthetic_traces(
            out_dir,
            layers=layers,
            seq_len=args.seq_len,
            num_needles=args.num_needles,
            needle_len=args.needle_len,
            seed=args.seed,
            route_block=args.route_block,
        )
    else:
        summary = capture_live_hf_traces(
            out_dir,
            model_id=args.model_id,
            prompt=args.prompt,
            layers=layers,
            device_map=args.device_map,
            dtype_str=args.dtype,
            max_seq_len=args.seq_len,
            route_block=args.route_block,
        )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
