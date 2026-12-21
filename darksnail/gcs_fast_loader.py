"""
darksnail.gcs_fast_loader: Fast Bounded-RAM Parallel GCS / Local Safetensors Shard Loader.

Eliminates the ~20-minute single-threaded GCS FUSE sequential read bottleneck when loading
large multi-shard checkpoints (such as `google/gemma-4-31B-it`, 58.3 GiB across shards)
on GCP Cloud Run GPU jobs:

  1. Builds an empty `meta`-device model skeleton via `from_config` (0 GiB allocated).
  2. Streams safetensors shards in parallel via a bounded `ThreadPoolExecutor` +
     `threading.Semaphore(max_inflight_shards)` so at most `max_inflight_shards` shards
     (~8-10 GiB transient CPU RAM, 0 B written to `tmpfs`) reside in memory at once:
       - Uses `google.cloud.storage` byte streaming directly from `gcs_model_uri`
         (`gs://<bucket>/<prefix>`) when supplied and installed, or
       - Reads local shard files in parallel threads when `gcs_model_uri` is omitted.
  3. Parses each completed shard in-memory via `safetensors.torch.load(raw_bytes)`, frees
     `raw_bytes` immediately, transfers tensors directly onto `device` with `torch_dtype`
     (preserving integer/bool buffers and float32 rotary/norm buffers), assigns them into
     the model skeleton, and drops the CPU shard dict immediately.
  4. Calls `model.tie_weights()`, cleanly materializes any remaining non-persistent `meta`
     buffers (e.g. `rotary_emb.inv_freq`, `embed_scale`, `position_ids`) on `device`, and
     asserts zero `meta` parameters or buffers remain.
  5. Gracefully falls back to `from_pretrained(...)` on error when
     `fallback_to_from_pretrained=True`.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed
import gc
import inspect
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import warnings

from safetensors.torch import load as safetensors_load
import torch
import torch.nn as nn


def _parse_gcs_uri(gcs_uri: str) -> Tuple[str, str]:
    """Splits `gs://<bucket>/<optional/prefix>` into `(bucket_name, prefix)`."""
    uri = str(gcs_uri).strip()
    if not uri.startswith("gs://"):
        raise ValueError(f"gcs_model_uri must start with 'gs://', got: {gcs_uri!r}")
    remainder = uri[len("gs://") :].strip("/")
    if not remainder:
        raise ValueError(f"Missing bucket name in gcs_model_uri: {gcs_uri!r}")
    parts = remainder.split("/", 1)
    bucket_name = parts[0]
    prefix = parts[1].strip("/") if len(parts) == 2 else ""
    return bucket_name, prefix


def _try_import_accelerate_setter() -> Optional[Callable[..., Any]]:
    try:
        from accelerate.utils import set_module_tensor_to_device  # type: ignore

        return set_module_tensor_to_device
    except Exception:
        return None


def _try_import_gcs_storage() -> Optional[Any]:
    try:
        from google.cloud import storage  # type: ignore

        return storage
    except Exception:
        return None


def _load_config(model_dir: Path, model_class: Optional[Any]) -> Any:
    """Loads model config from `model_dir`, supporting both HuggingFace and custom classes."""
    if model_class is not None:
        cfg_cls = getattr(model_class, "config_class", None)
        if cfg_cls is not None and hasattr(cfg_cls, "from_pretrained"):
            try:
                return cfg_cls.from_pretrained(str(model_dir))
            except Exception:
                pass

    try:
        from transformers import AutoConfig  # type: ignore

        return AutoConfig.from_pretrained(str(model_dir))
    except Exception as exc_auto:
        cfg_file = model_dir / "config.json"
        if cfg_file.is_file():
            raw = json.loads(cfg_file.read_text(encoding="utf-8"))
            if model_class is not None:
                cfg_cls = getattr(model_class, "config_class", None)
                if cfg_cls is not None:
                    if hasattr(cfg_cls, "from_dict"):
                        return cfg_cls.from_dict(raw)
                    return cfg_cls(**raw)
            return raw
        raise RuntimeError(
            f"Failed to load model config from {model_dir}: {type(exc_auto).__name__}: {exc_auto}"
        ) from exc_auto


def _candidate_model_classes(model_class: Optional[Any]) -> List[Any]:
    """Returns ordered candidate HF model classes (`AutoModelForCausalLM` -> `AutoModelForImageTextToText`)."""
    if model_class is not None:
        return [model_class]

    import transformers  # type: ignore

    candidates: List[Any] = []
    for attr in (
        "AutoModelForCausalLM",
        "AutoModelForImageTextToText",
        "AutoModelForVision2Seq",
    ):
        cls = getattr(transformers, attr, None)
        if cls is not None and cls not in candidates:
            candidates.append(cls)
    if not candidates:
        raise RuntimeError("No compatible AutoModel class found in `transformers`.")
    return candidates


def _build_meta_skeleton(
    config: Any,
    model_class: Optional[Any],
) -> Tuple[nn.Module, Any]:
    """Constructs an empty model skeleton on the `meta` device with 0 bytes allocated."""
    candidates = _candidate_model_classes(model_class)
    last_exc: Optional[BaseException] = None

    for cls in candidates:
        try:
            with torch.device("meta"):
                model = cls.from_config(config)
            return model, cls
        except Exception as exc_meta:
            last_exc = exc_meta
            # Secondary fallback: accelerate.init_empty_weights() if available
            try:
                from accelerate import init_empty_weights  # type: ignore

                with init_empty_weights():
                    model = cls.from_config(config)
                return model, cls
            except Exception as exc_acc:
                last_exc = exc_acc
                continue

    raise RuntimeError(
        f"Failed to construct meta-device skeleton via {[getattr(c, '__name__', str(c)) for c in candidates]}: "
        f"{type(last_exc).__name__}: {last_exc}"
    ) from last_exc


def _discover_shard_names(
    model_dir: Path,
    *,
    gcs_storage: Optional[Any] = None,
    gcs_bucket: Optional[str] = None,
    gcs_prefix: str = "",
) -> Tuple[List[str], Optional[Dict[str, str]]]:
    """Locates safetensors shard filenames from `model.safetensors.index.json` or single-file checkpoints."""
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = dict(index_data.get("weight_map", {}))
        if not weight_map:
            raise ValueError(f"Empty weight_map in {index_path}")
        shards = list(dict.fromkeys(weight_map.values()))
        return shards, weight_map

    single_path = model_dir / "model.safetensors"
    if single_path.is_file():
        return ["model.safetensors"], None

    local_st = sorted(p.name for p in model_dir.glob("*.safetensors") if p.is_file())
    if local_st:
        return local_st, None

    # Fallback: fetch index JSON directly from GCS if local directory only has config.json
    if gcs_storage is not None and gcs_bucket is not None:
        client = gcs_storage.Client()
        bucket = client.bucket(gcs_bucket)
        idx_blob_name = f"{gcs_prefix}/model.safetensors.index.json" if gcs_prefix else "model.safetensors.index.json"
        idx_blob = bucket.blob(idx_blob_name)
        try:
            raw_idx = idx_blob.download_as_bytes()
            index_data = json.loads(raw_idx.decode("utf-8"))
            weight_map = dict(index_data.get("weight_map", {}))
            if weight_map:
                return list(dict.fromkeys(weight_map.values())), weight_map
        except Exception:
            pass
        return ["model.safetensors"], None

    raise FileNotFoundError(
        f"No model.safetensors.index.json or *.safetensors shards found in {model_dir}"
    )


def _resolve_module_leaf(model: nn.Module, key: str) -> Optional[Tuple[nn.Module, str]]:
    """Resolves `(parent_module, leaf_attr)` for a dotted state_dict key, or None if absent."""
    parts = key.split(".")
    parent: Any = model
    for part in parts[:-1]:
        if isinstance(parent, nn.Module):
            sub = parent._modules.get(part)
            if sub is None:
                sub = getattr(parent, part, None)
            if sub is None:
                return None
            parent = sub
        else:
            return None
    if not isinstance(parent, nn.Module):
        return None
    leaf = parts[-1]
    if leaf in parent._parameters or leaf in parent._buffers or hasattr(parent, leaf):
        return parent, leaf
    return None


def _resolve_target_dtype(
    key: str,
    tensor: torch.Tensor,
    *,
    is_buffer: bool,
    existing: Optional[torch.Tensor],
    torch_dtype: torch.dtype,
) -> torch.dtype:
    """
    Preserves integer/bool dtypes and float32 rotary/norm buffers cleanly while casting
    floating-point parameters (and standard floating buffers) to `torch_dtype`.
    """
    if not tensor.is_floating_point():
        return tensor.dtype
    if is_buffer:
        key_l = key.lower()
        if (
            "inv_freq" in key_l
            or "rotary" in key_l
            or "norm" in key_l
            or (
                existing is not None
                and existing.dtype == torch.float32
                and tensor.dtype == torch.float32
            )
        ):
            return torch.float32
    if existing is not None and not existing.is_floating_point():
        return existing.dtype
    return torch_dtype


def _assign_tensor_to_model(
    model: nn.Module,
    key: str,
    tensor: torch.Tensor,
    *,
    target_device: torch.device,
    torch_dtype: torch.dtype,
    accelerate_setter: Optional[Callable[..., Any]] = None,
) -> bool:
    """Transfers `tensor` onto `target_device` and binds it into `model` in place."""
    resolved = _resolve_module_leaf(model, key)
    if resolved is None:
        return False
    parent, leaf = resolved

    is_param = leaf in parent._parameters
    is_buf = leaf in parent._buffers
    existing = parent._parameters.get(leaf) if is_param else (parent._buffers.get(leaf) if is_buf else None)
    dest_dtype = _resolve_target_dtype(
        key,
        tensor,
        is_buffer=is_buf and not is_param,
        existing=existing,
        torch_dtype=torch_dtype,
    )

    if accelerate_setter is not None and (is_param or is_buf):
        try:
            accelerate_setter(
                model,
                key,
                device=target_device,
                value=tensor,
                dtype=dest_dtype,
            )
            return True
        except Exception:
            pass

    moved = tensor.to(device=target_device, dtype=dest_dtype)
    if is_param:
        req_grad = bool(existing.requires_grad) if existing is not None else False
        if not moved.is_floating_point() and not moved.is_complex():
            req_grad = False
        parent._parameters[leaf] = nn.Parameter(moved, requires_grad=req_grad)
        return True
    if is_buf:
        parent._buffers[leaf] = moved
        return True
    setattr(parent, leaf, moved)
    return True


def _try_reinstantiate_buffer_module(
    mod: nn.Module,
    target_device: torch.device,
) -> Optional[nn.Module]:
    """
    Re-instantiates a parameter-free module (e.g. `RotaryEmbedding`) cleanly on `target_device`
    so non-persistent buffers like `inv_freq` / `full_attention_inv_freq` match exact HF formulas.
    """
    # Never re-instantiate modules that own parameters (avoids reallocating huge Embedding/Linear layers).
    if any(True for _ in mod.parameters(recurse=True)):
        return None

    cls = type(mod)
    cfg = getattr(mod, "config", None)
    if cfg is not None:
        for factory in (
            lambda: cls(config=cfg, device=target_device),
            lambda: cls(cfg, device=target_device),
            lambda: cls(config=cfg),
            lambda: cls(cfg),
        ):
            try:
                with torch.device(target_device):
                    fresh = factory()
                return fresh
            except Exception:
                continue

    # Inspect `__init__` and reconstruct from existing scalar/config attributes on `mod`
    try:
        sig = inspect.signature(cls.__init__)
        kwargs: Dict[str, Any] = {}
        ok = True
        for name, param in list(sig.parameters.items())[1:]:
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            if name == "device":
                kwargs[name] = target_device
            elif hasattr(mod, name):
                val = getattr(mod, name)
                if isinstance(val, torch.Tensor) and val.is_meta:
                    if param.default is inspect.Parameter.empty:
                        ok = False
                        break
                    continue
                kwargs[name] = val
            elif param.default is inspect.Parameter.empty:
                ok = False
                break
        if ok:
            with torch.device(target_device):
                return cls(**kwargs)
    except Exception:
        pass
    return None


def _materialize_remaining_meta_buffers(
    model: nn.Module,
    target_device: torch.device,
) -> List[str]:
    """
    Materializes any remaining non-persistent buffers left on `meta` (such as `rotary_emb.inv_freq`,
    `embed_scale`, or `position_ids`) cleanly onto `target_device`.
    """
    materialized: List[str] = []

    for mod_name, mod in model.named_modules():
        meta_buf_names = [
            b_name
            for b_name, buf in mod._buffers.items()
            if isinstance(buf, torch.Tensor) and buf.is_meta
        ]
        meta_attr_names = [
            a_name
            for a_name, val in mod.__dict__.items()
            if isinstance(val, torch.Tensor) and val.is_meta
        ]
        if not meta_buf_names and not meta_attr_names:
            continue

        # 1. Try clean re-instantiation for parameter-free modules (e.g. HF RotaryEmbedding)
        fresh = _try_reinstantiate_buffer_module(mod, target_device)
        if fresh is not None:
            for b_name in list(meta_buf_names):
                f_buf = fresh._buffers.get(b_name)
                if isinstance(f_buf, torch.Tensor) and not f_buf.is_meta:
                    mod._buffers[b_name] = f_buf.to(device=target_device)
                    materialized.append(f"{mod_name}.{b_name}" if mod_name else b_name)
            for a_name in list(meta_attr_names):
                f_val = getattr(fresh, a_name, None)
                if isinstance(f_val, torch.Tensor) and not f_val.is_meta:
                    setattr(mod, a_name, f_val.to(device=target_device))
            # Re-check if any meta buffers remain on this module
            meta_buf_names = [
                b_name
                for b_name, buf in mod._buffers.items()
                if isinstance(buf, torch.Tensor) and buf.is_meta
            ]
            if not meta_buf_names:
                continue

        # 2. Targeted analytical reconstruction for remaining standard non-persistent buffers
        for b_name in meta_buf_names:
            buf = mod._buffers[b_name]
            assert buf is not None
            full_name = f"{mod_name}.{b_name}" if mod_name else b_name
            b_lower = b_name.lower()

            if "inv_freq" in b_lower:
                rebuilt: Optional[torch.Tensor] = None
                rope_fn = getattr(mod, "rope_init_fn", None)
                cfg = getattr(mod, "config", None)
                if callable(rope_fn) and cfg is not None:
                    try:
                        out = rope_fn(cfg, device=target_device)
                        cand = out[0] if isinstance(out, tuple) else out
                        if isinstance(cand, torch.Tensor) and cand.shape == buf.shape:
                            rebuilt = cand.to(device=target_device, dtype=torch.float32)
                    except Exception:
                        rebuilt = None
                if rebuilt is None:
                    base = float(
                        getattr(mod, "base", getattr(mod, "rope_theta", 10000.0))
                    )
                    n_freq = int(buf.numel())
                    dim = max(2, 2 * n_freq)
                    rebuilt = (
                        1.0
                        / (
                            base
                            ** (
                                torch.arange(0, dim, 2, device=target_device, dtype=torch.float32)[:n_freq]
                                / float(dim)
                            )
                        )
                    ).reshape(buf.shape)
                mod._buffers[b_name] = rebuilt
                materialized.append(full_name)
            elif b_lower == "embed_scale" and buf.ndim == 0:
                emb_dim = getattr(mod, "embedding_dim", getattr(mod, "hidden_size", None))
                scale_val = math.sqrt(float(emb_dim)) if emb_dim is not None else 1.0
                mod._buffers[b_name] = torch.tensor(scale_val, device=target_device, dtype=buf.dtype)
                materialized.append(full_name)
            elif "position_ids" in b_lower:
                mod._buffers[b_name] = (
                    torch.arange(buf.numel(), device=target_device, dtype=buf.dtype).reshape(buf.shape)
                )
                materialized.append(full_name)
            elif any(tok in b_lower for tok in ("causal_mask", "tril", "bias")):
                mod._buffers[b_name] = torch.tril(
                    torch.ones(buf.shape, device=target_device, dtype=buf.dtype)
                )
                materialized.append(full_name)
            else:
                # Generic fallback: zero-initialize non-persistent scratch buffers
                mod._buffers[b_name] = torch.zeros(buf.shape, device=target_device, dtype=buf.dtype)
                materialized.append(full_name)

    return materialized


def _ensure_tied_weights(model: nn.Module) -> None:
    """Calls `model.tie_weights()` and enforces word-embedding tie when `lm_head.weight` is still on meta."""
    if hasattr(model, "tie_weights") and callable(model.tie_weights):
        model.tie_weights()

    # Safety check for tied output embeddings that may remain on meta
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    tie_flag = bool(
        getattr(cfg, "tie_word_embeddings", False)
        or getattr(text_cfg, "tie_word_embeddings", False)
    )
    if tie_flag and hasattr(model, "get_input_embeddings") and hasattr(model, "get_output_embeddings"):
        inp_emb = model.get_input_embeddings()
        out_emb = model.get_output_embeddings()
        if (
            inp_emb is not None
            and out_emb is not None
            and hasattr(inp_emb, "weight")
            and hasattr(out_emb, "weight")
            and isinstance(inp_emb.weight, torch.Tensor)
            and isinstance(out_emb.weight, torch.Tensor)
            and not inp_emb.weight.is_meta
            and out_emb.weight.is_meta
        ):
            out_emb.weight = inp_emb.weight


def _fallback_from_pretrained(
    model_dir: Union[str, Path],
    *,
    model_class: Optional[Any],
    torch_dtype: torch.dtype,
    target_device: torch.device,
) -> nn.Module:
    """Fallback loader using standard `from_pretrained(..., torch_dtype=..., device_map='auto')`."""
    candidates = _candidate_model_classes(model_class)
    last_exc: Optional[BaseException] = None
    for cls in candidates:
        try:
            try:
                return cls.from_pretrained(
                    str(model_dir),
                    torch_dtype=torch_dtype,
                    device_map="auto",
                )
            except TypeError:
                loaded = cls.from_pretrained(str(model_dir), torch_dtype=torch_dtype)
                return loaded.to(device=target_device)
        except Exception as exc:
            last_exc = exc
            continue
    raise RuntimeError(
        f"Fallback from_pretrained failed for {model_dir}: {type(last_exc).__name__}: {last_exc}"
    ) from last_exc


def load_hf_model_fast_from_gcs(
    model_dir: Union[str, Path],
    *,
    gcs_model_uri: Optional[str] = None,
    model_class: Optional[Any] = None,
    torch_dtype: torch.dtype = torch.bfloat16,
    device: Union[str, torch.device] = "cuda:0",
    max_workers: int = 4,
    max_inflight_shards: int = 2,
    fallback_to_from_pretrained: bool = True,
    verbose: bool = True,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Loads a HuggingFace safetensors model directly to `device` using bounded parallel shard
    streaming (0 B written to `tmpfs`, at most `max_inflight_shards` shards in CPU RAM at once).

    Returns `(model, telemetry_dict)` with `elapsed_sec`, `bytes_loaded`, `throughput_mb_s`,
    `num_shards`, and `loader_mode`.
    """
    t0 = time.perf_counter()
    model_path = Path(model_dir)
    target_device = torch.device(device)
    eff_workers = max(1, int(max_workers))
    eff_inflight = max(1, int(max_inflight_shards))

    try:
        # 1. Determine GCS SDK vs local parallel read mode
        gcs_storage = None
        gcs_bucket: Optional[str] = None
        gcs_prefix = ""
        loader_mode = "local_parallel"

        if gcs_model_uri:
            gcs_bucket, gcs_prefix = _parse_gcs_uri(gcs_model_uri)
            gcs_storage = _try_import_gcs_storage()
            if gcs_storage is not None:
                loader_mode = "gcs_sdk_parallel"
            elif verbose:
                print(
                    "[FastLoader] `google.cloud.storage` not installed; "
                    f"falling back to local parallel shard reads from {model_path}."
                )

        # 2. Load config, discover shards, and construct empty meta skeleton
        config = _load_config(model_path, model_class)
        shard_names, _weight_map = _discover_shard_names(
            model_path,
            gcs_storage=gcs_storage,
            gcs_bucket=gcs_bucket,
            gcs_prefix=gcs_prefix,
        )
        model, resolved_cls = _build_meta_skeleton(config, model_class)
        accelerate_setter = _try_import_accelerate_setter()

        if verbose:
            print(
                f"[FastLoader] mode={loader_mode} | shards={len(shard_names)} | "
                f"workers={eff_workers} | max_inflight={eff_inflight} | "
                f"target={target_device} ({torch_dtype}) | class={getattr(resolved_cls, '__name__', resolved_cls)}"
            )

        # 3. Bounded parallel shard streaming -> in-memory safetensors parse -> direct device placement
        inflight_sem = threading.Semaphore(eff_inflight)
        stop_event = threading.Event()
        thread_local = threading.local()

        def _fetch_shard(shard_name: str) -> Tuple[str, Optional[bytes]]:
            if stop_event.is_set():
                return shard_name, None
            inflight_sem.acquire()
            if stop_event.is_set():
                inflight_sem.release()
                return shard_name, None
            try:
                if loader_mode == "gcs_sdk_parallel" and gcs_storage is not None and gcs_bucket is not None:
                    client = getattr(thread_local, "client", None)
                    if client is None:
                        client = gcs_storage.Client()
                        thread_local.client = client
                    blob_name = f"{gcs_prefix}/{shard_name}" if gcs_prefix else shard_name
                    raw_bytes = client.bucket(gcs_bucket).blob(blob_name).download_as_bytes()
                else:
                    raw_bytes = (model_path / shard_name).read_bytes()
                return shard_name, raw_bytes
            except BaseException:
                inflight_sem.release()
                raise

        bytes_loaded = 0
        num_tensors_loaded = 0
        unexpected_keys: List[str] = []

        with ThreadPoolExecutor(max_workers=min(eff_workers, max(1, len(shard_names)))) as executor:
            futures: List[Future[Tuple[str, Optional[bytes]]]] = [
                executor.submit(_fetch_shard, name) for name in shard_names
            ]
            try:
                for shard_idx, fut in enumerate(as_completed(futures), start=1):
                    shard_name, raw_bytes = fut.result()
                    if raw_bytes is None:
                        continue
                    try:
                        shard_nbytes = len(raw_bytes)
                        bytes_loaded += shard_nbytes
                        sd = safetensors_load(raw_bytes)
                        del raw_bytes

                        for key, tensor in sd.items():
                            assigned = _assign_tensor_to_model(
                                model,
                                key,
                                tensor,
                                target_device=target_device,
                                torch_dtype=torch_dtype,
                                accelerate_setter=accelerate_setter,
                            )
                            if assigned:
                                num_tensors_loaded += 1
                            else:
                                unexpected_keys.append(key)
                        del sd
                    finally:
                        inflight_sem.release()

                    if verbose and (shard_idx == len(shard_names) or shard_idx % max(1, len(shard_names) // 4) == 0):
                        dt = max(1e-6, time.perf_counter() - t0)
                        mb_s = (bytes_loaded / (1024.0 * 1024.0)) / dt
                        print(
                            f"[FastLoader] Shard {shard_idx}/{len(shard_names)} ({shard_name}) "
                            f"| {bytes_loaded / (1024**3):.2f} GiB | {mb_s:.1f} MB/s"
                        )
            except BaseException:
                stop_event.set()
                for f in futures:
                    f.cancel()
                # Unblock any worker waiting on `inflight_sem.acquire()` so shutdown exits immediately
                for _ in range(len(shard_names) + eff_workers):
                    inflight_sem.release()
                raise

        # 4. Tie embeddings and materialize non-persistent meta buffers (e.g. rotary_emb.inv_freq)
        _ensure_tied_weights(model)
        materialized_buffers = _materialize_remaining_meta_buffers(model, target_device)

        # 5. Strict verification: zero meta parameters or buffers remain
        remaining_meta_params = [n for n, p in model.named_parameters() if p.is_meta]
        remaining_meta_buffers = [n for n, b in model.named_buffers() if b.is_meta]
        if remaining_meta_params:
            raise RuntimeError(
                f"Fast loader left {len(remaining_meta_params)} parameters on meta device: "
                f"{remaining_meta_params[:8]}"
            )
        if remaining_meta_buffers:
            raise RuntimeError(
                f"Fast loader left {len(remaining_meta_buffers)} buffers on meta device: "
                f"{remaining_meta_buffers[:8]}"
            )

        gc.collect()
        elapsed = time.perf_counter() - t0
        throughput_mb_s = (bytes_loaded / (1024.0 * 1024.0)) / max(elapsed, 1e-9)

        telemetry: Dict[str, Any] = {
            "elapsed_sec": round(elapsed, 4),
            "bytes_loaded": int(bytes_loaded),
            "throughput_mb_s": round(throughput_mb_s, 6),
            "num_shards": int(len(shard_names)),
            "loader_mode": loader_mode,
            "num_tensors_loaded": int(num_tensors_loaded),
            "unexpected_keys_count": int(len(unexpected_keys)),
            "materialized_meta_buffers": materialized_buffers,
            "device": str(target_device),
            "torch_dtype": str(torch_dtype),
            "max_workers": int(eff_workers),
            "max_inflight_shards": int(eff_inflight),
            "gcs_model_uri": gcs_model_uri,
        }
        if verbose:
            print(
                f"[FastLoader] DONE in {elapsed:.2f}s | {bytes_loaded / (1024**3):.2f} GiB "
                f"| {throughput_mb_s:.1f} MB/s | mode={loader_mode} | "
                f"materialized_buffers={len(materialized_buffers)}"
            )
        return model, telemetry

    except Exception as exc:
        if not fallback_to_from_pretrained:
            raise
        msg = f"[FastLoader] Fast parallel load failed ({type(exc).__name__}: {exc}); falling back to from_pretrained()."
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        if verbose:
            print(msg)

        t_fb = time.perf_counter()
        model = _fallback_from_pretrained(
            model_path,
            model_class=model_class,
            torch_dtype=torch_dtype,
            target_device=target_device,
        )
        elapsed_total = time.perf_counter() - t0
        fallback_elapsed = time.perf_counter() - t_fb
        bytes_on_disk = sum(
            p.stat().st_size for p in model_path.glob("*.safetensors") if p.is_file()
        ) if model_path.is_dir() else 0
        telemetry = {
            "elapsed_sec": round(elapsed_total, 4),
            "fallback_elapsed_sec": round(fallback_elapsed, 4),
            "bytes_loaded": int(bytes_on_disk),
            "throughput_mb_s": round(
                (bytes_on_disk / (1024.0 * 1024.0)) / max(fallback_elapsed, 1e-9), 2
            ),
            "num_shards": int(len(list(model_path.glob("*.safetensors")))) if model_path.is_dir() else 0,
            "loader_mode": "from_pretrained_fallback",
            "fallback_error": f"{type(exc).__name__}: {exc}",
            "device": str(target_device),
            "torch_dtype": str(torch_dtype),
            "max_workers": int(eff_workers),
            "max_inflight_shards": int(eff_inflight),
            "gcs_model_uri": gcs_model_uri,
        }
        return model, telemetry


__all__ = [
    "load_hf_model_fast_from_gcs",
]
