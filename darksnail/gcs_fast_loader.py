"""
darksnail.gcs_fast_loader: Fast Bounded-RAM Parallel Byte-Range GCS / Local Safetensors Loader.

Eliminates both:
  1. The ~20-minute single-threaded GCS FUSE sequential read bottleneck when loading large
     checkpoints (such as `google/gemma-4-31B-it`, 58.28 GiB across just 2 shards of
     46.37 GiB + 11.89 GiB) on GCP Cloud Run GPU jobs, AND
  2. The CPU RAM OOM crash caused by downloading an entire 46.37 GiB shard into memory
     via whole-blob `download_as_bytes()`.

How it works (0 B written to `tmpfs`, <= ~5-6 GiB peak CPU RAM, 16x concurrent range GETs):
  1. Builds an empty `meta`-device model skeleton via `from_config` (0 GiB allocated).
  2. Reads ONLY the tiny (~100 KB) safetensors binary header from each shard (`[0..8+N)`)
     to obtain exact tensor byte offsets, dtypes, and shapes.
  3. Packs contiguous small/medium tensors into `<= chunk_size_mb` (default `128 MiB`) byte
     ranges and splits any giant tensor (`> chunk_size_mb`, e.g. 220 MiB MLP weights or the
     2.63 GiB `embed_tokens` table) into parallel `<= chunk_size_mb` sub-ranges.
  4. Streams byte ranges concurrently via `ThreadPoolExecutor(max_workers=16)` with a strict
     sliding window of at most `max_inflight_chunks` (default `20`) active range requests:
       - Uses `google.cloud.storage` ranged `download_to_file(BytesIO, start=s, end=e-1)`
         (writable zero-copy buffer, avoiding `download_as_bytes()`'s 2x `getvalue()` copy)
         when `gcs_model_uri` (`gs://<bucket>/<prefix>`) is supplied and installed, or
       - Reads local / GCS FUSE files via ranged `seek`/`read` across parallel threads.
  5. Reconstructs tensors zero-copy from the range buffer, transfers them directly onto
     `device` with `torch_dtype` (preserving integer/bool buffers and float32 rotary/norm
     buffers), binds them into the model skeleton, and immediately drops the CPU buffer.
  6. Calls `model.tie_weights()`, cleanly materializes any remaining non-persistent `meta`
     buffers (e.g. `rotary_emb.inv_freq`, `embed_scale`, `position_ids`) on `device`, and
     asserts zero `meta` parameters or buffers remain.
  7. Gracefully falls back to `from_pretrained(...)` on error when
     `fallback_to_from_pretrained=True`.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
import gc
import inspect
import io
import json
import math
from pathlib import Path
import struct
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import warnings

import torch
import torch.nn as nn


# Standard safetensors dtype tags -> PyTorch dtypes (little-endian on x86_64 / arm64)
_SAFETENSORS_DTYPE_MAP: Dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
for _st_name, _pt_attr in (
    ("F8_E4M3", "float8_e4m3fn"),
    ("F8_E5M2", "float8_e5m2"),
    ("U16", "uint16"),
    ("U32", "uint32"),
    ("U64", "uint64"),
):
    _dt = getattr(torch, _pt_attr, None)
    if _dt is not None:
        _SAFETENSORS_DTYPE_MAP[_st_name] = _dt


@dataclass(frozen=True)
class _TensorSlice:
    key: str
    dtype: torch.dtype
    shape: Tuple[int, ...]
    abs_start: int
    abs_end: int

    @property
    def nbytes(self) -> int:
        return self.abs_end - self.abs_start


@dataclass
class _PackedChunkTask:
    shard_name: str
    abs_start: int
    abs_end: int
    tensors: List[_TensorSlice]

    @property
    def nbytes(self) -> int:
        return self.abs_end - self.abs_start


@dataclass
class _SplitTensorState:
    tensor: _TensorSlice
    total_parts: int
    received_bytes: int = 0
    received_parts: int = 0
    buf: Optional[torch.Tensor] = field(default=None, repr=False)


@dataclass
class _SplitTensorPartTask:
    shard_name: str
    abs_start: int
    abs_end: int
    rel_offset: int
    state: _SplitTensorState

    @property
    def nbytes(self) -> int:
        return self.abs_end - self.abs_start


_RangeTask = Union[_PackedChunkTask, _SplitTensorPartTask]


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
                model = cls.from_config(config) if hasattr(cls, "from_config") else cls(config)
            return model, cls
        except Exception as exc_meta:
            last_exc = exc_meta
            try:
                from accelerate import init_empty_weights  # type: ignore

                with init_empty_weights():
                    model = cls.from_config(config) if hasattr(cls, "from_config") else cls(config)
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


def _download_gcs_range(
    blob: Any,
    start: int,
    end_exclusive: int,
    *,
    max_retries: int = 3,
) -> Union[io.BytesIO, bytes, bytearray]:
    """
    Downloads `[start, end_exclusive)` from a GCS `Blob` using inclusive HTTP Range bounds
    (`start=start, end=end_exclusive - 1`). Prefers `download_to_file(BytesIO)` to avoid
    `download_as_bytes()`'s extra full-buffer `getvalue()` copy.
    """
    expected = end_exclusive - start
    if expected <= 0:
        return b""
    inclusive_end = end_exclusive - 1

    last_exc: Optional[BaseException] = None
    for attempt in range(max(1, int(max_retries))):
        try:
            if hasattr(blob, "download_to_file") and callable(blob.download_to_file):
                bio = io.BytesIO()
                try:
                    blob.download_to_file(bio, start=start, end=inclusive_end, raw_download=True)
                except TypeError:
                    bio = io.BytesIO()
                    blob.download_to_file(bio, start=start, end=inclusive_end)
                if bio.tell() != expected:
                    raise IOError(
                        f"Short GCS range read for {getattr(blob, 'name', blob)}: "
                        f"expected {expected} bytes for [{start}, {end_exclusive}), got {bio.tell()}"
                    )
                return bio

            try:
                raw = blob.download_as_bytes(start=start, end=inclusive_end, raw_download=True)
            except TypeError:
                try:
                    raw = blob.download_as_bytes(start=start, end=inclusive_end)
                except TypeError:
                    # Legacy mock fallback without range kwargs
                    raw = blob.download_as_bytes()[start:end_exclusive]
            if len(raw) != expected:
                raise IOError(
                    f"Short GCS range read for {getattr(blob, 'name', blob)}: "
                    f"expected {expected} bytes for [{start}, {end_exclusive}), got {len(raw)}"
                )
            return raw
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(0.5 * (2**attempt))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _read_local_range(path: Path, start: int, end_exclusive: int) -> bytearray:
    """Thread-safe ranged read of `[start, end_exclusive)` into a writable `bytearray`."""
    expected = end_exclusive - start
    if expected <= 0:
        return bytearray()
    buf = bytearray(expected)
    mv = memoryview(buf)
    with open(path, "rb") as f:
        f.seek(start)
        read_total = 0
        while read_total < expected:
            n = f.readinto(mv[read_total:])
            if not n:
                raise IOError(
                    f"Short local range read for {path}: expected {expected} bytes at offset {start}, got {read_total}"
                )
            read_total += n
    return buf


def _buffer_as_memoryview(raw_obj: Union[io.BytesIO, bytes, bytearray, memoryview]) -> memoryview:
    if isinstance(raw_obj, io.BytesIO):
        return raw_obj.getbuffer()
    return memoryview(raw_obj)


def _slice_tensor_from_memoryview(
    mv: memoryview,
    rel_start: int,
    rel_end: int,
    dtype: torch.dtype,
    shape: Tuple[int, ...],
) -> torch.Tensor:
    """Creates a CPU tensor view over `mv[rel_start:rel_end]` cleanly (even for unaligned offsets)."""
    nbytes = rel_end - rel_start
    if nbytes == 0:
        return torch.empty(shape, dtype=dtype)
    sub_mv = mv[rel_start:rel_end]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        try:
            return torch.frombuffer(sub_mv, dtype=dtype).reshape(shape)
        except (RuntimeError, ValueError):
            # Fallback if a preceding 1-byte tensor misaligned this view for `frombuffer`
            raw_copy = bytearray(sub_mv)
            return torch.frombuffer(raw_copy, dtype=dtype).reshape(shape)


def _parse_safetensors_header(
    shard_name: str,
    read_range_fn: Callable[[str, int, int], Union[io.BytesIO, bytes, bytearray]],
) -> Tuple[int, List[_TensorSlice]]:
    """
    Reads ONLY the safetensors header (`8 + header_len` bytes) of `shard_name` and returns
    `(header_total_bytes, sorted_tensor_slices)`.
    """
    raw_len_obj = read_range_fn(shard_name, 0, 8)
    raw_len_mv = _buffer_as_memoryview(raw_len_obj)
    if len(raw_len_mv) != 8:
        raise ValueError(f"Truncated safetensors header length in {shard_name}")
    (header_len,) = struct.unpack("<Q", raw_len_mv)
    if header_len <= 0 or header_len > 256 * 1024 * 1024:
        raise ValueError(f"Invalid safetensors header length {header_len} in {shard_name}")

    raw_hdr_obj = read_range_fn(shard_name, 8, 8 + header_len)
    raw_hdr_mv = _buffer_as_memoryview(raw_hdr_obj)
    header = json.loads(bytes(raw_hdr_mv).decode("utf-8"))

    data_base = 8 + header_len
    slices: List[_TensorSlice] = []
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(meta, dict):
            continue
        dtype_str = str(meta["dtype"])
        if dtype_str not in _SAFETENSORS_DTYPE_MAP:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for key {key!r} in {shard_name}")
        dtype = _SAFETENSORS_DTYPE_MAP[dtype_str]
        shape = tuple(int(dim) for dim in meta["shape"])
        rel_start, rel_end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        expected_nbytes = int(math.prod(shape)) * int(dtype.itemsize) if shape else int(dtype.itemsize)
        if (rel_end - rel_start) != expected_nbytes:
            raise ValueError(
                f"Safetensors byte-length mismatch for {key!r} in {shard_name}: "
                f"offsets span {rel_end - rel_start} B, expected {expected_nbytes} B for {shape} {dtype}"
            )
        slices.append(
            _TensorSlice(
                key=key,
                dtype=dtype,
                shape=shape,
                abs_start=data_base + rel_start,
                abs_end=data_base + rel_end,
            )
        )

    slices.sort(key=lambda s: s.abs_start)
    return data_base, slices


def _plan_range_tasks(
    shard_slices: Sequence[Tuple[str, List[_TensorSlice]]],
    *,
    chunk_size_bytes: int,
) -> Tuple[List[_TensorSlice], List[_RangeTask]]:
    """
    Plans bounded-size (`<= chunk_size_bytes`) range tasks across all shards:
      - 0-byte tensors are returned separately for immediate materialization.
      - Consecutive tensors `<= chunk_size_bytes` are greedily packed into single range GETs
        spanning at most `chunk_size_bytes`.
      - Large tensors (`> chunk_size_bytes`, e.g. 220 MiB MLP weights or 2.63 GiB `embed_tokens`)
        are split into parallel `<= chunk_size_bytes` sub-range tasks that assemble into a
        single CPU buffer and immediately transfer to the target device once complete.
    """
    eff_chunk = max(1, int(chunk_size_bytes))
    empty_tensors: List[_TensorSlice] = []
    tasks: List[_RangeTask] = []

    for shard_name, slices in shard_slices:
        cur_tensors: List[_TensorSlice] = []
        cur_start = 0
        cur_end = 0

        def _flush_packed() -> None:
            nonlocal cur_tensors, cur_start, cur_end
            if cur_tensors:
                tasks.append(
                    _PackedChunkTask(
                        shard_name=shard_name,
                        abs_start=cur_start,
                        abs_end=cur_end,
                        tensors=cur_tensors,
                    )
                )
                cur_tensors = []
                cur_start = 0
                cur_end = 0

        for ts in slices:
            if ts.nbytes == 0:
                empty_tensors.append(ts)
                continue

            if ts.nbytes > eff_chunk:
                _flush_packed()
                n_parts = (ts.nbytes + eff_chunk - 1) // eff_chunk
                state = _SplitTensorState(tensor=ts, total_parts=n_parts)
                for p_idx in range(n_parts):
                    rel_off = p_idx * eff_chunk
                    part_start = ts.abs_start + rel_off
                    part_end = min(ts.abs_end, part_start + eff_chunk)
                    tasks.append(
                        _SplitTensorPartTask(
                            shard_name=shard_name,
                            abs_start=part_start,
                            abs_end=part_end,
                            rel_offset=rel_off,
                            state=state,
                        )
                    )
                continue

            if not cur_tensors:
                cur_tensors = [ts]
                cur_start = ts.abs_start
                cur_end = ts.abs_end
            elif (ts.abs_end - cur_start) <= eff_chunk and ts.abs_start >= cur_end:
                cur_tensors.append(ts)
                cur_end = ts.abs_end
            else:
                _flush_packed()
                cur_tensors = [ts]
                cur_start = ts.abs_start
                cur_end = ts.abs_end

        _flush_packed()

    return empty_tensors, tasks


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
            # Ensure owned contiguous tensor when passing through accelerate
            val = tensor.to(device=target_device, dtype=dest_dtype, copy=(target_device.type == "cpu"))
            accelerate_setter(
                model,
                key,
                device=target_device,
                value=val,
                dtype=dest_dtype,
            )
            return True
        except Exception:
            pass

    # Always copy on CPU so the model never holds a view into a transient chunk buffer
    moved = tensor.to(device=target_device, dtype=dest_dtype, copy=(target_device.type == "cpu"))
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
            meta_buf_names = [
                b_name
                for b_name, buf in mod._buffers.items()
                if isinstance(buf, torch.Tensor) and buf.is_meta
            ]
            if not meta_buf_names:
                continue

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
                    base = float(getattr(mod, "base", getattr(mod, "rope_theta", 10000.0)))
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
                mod._buffers[b_name] = torch.zeros(buf.shape, device=target_device, dtype=buf.dtype)
                materialized.append(full_name)

    return materialized


def _ensure_tied_weights(model: nn.Module) -> None:
    """Calls `model.tie_weights()` and enforces word-embedding tie when `lm_head.weight` is still on meta."""
    if hasattr(model, "tie_weights") and callable(model.tie_weights):
        model.tie_weights()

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
    max_workers: int = 16,
    max_inflight_shards: int = 2,
    chunk_size_bytes: int = 128 * 1024 * 1024,
    max_inflight_chunks: Optional[int] = None,
    fallback_to_from_pretrained: bool = True,
    verbose: bool = True,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Loads a HuggingFace safetensors model directly to `device` using bounded parallel
    byte-range streaming (`0 B` written to `tmpfs`, `<= ~5-6 GiB` peak CPU RAM even on
    46+ GiB single shards, and `16x` concurrent GCS range GETs).

    Returns `(model, telemetry_dict)` with `elapsed_sec`, `bytes_loaded`, `throughput_mb_s`,
    `num_shards`, `num_range_requests`, `chunk_size_bytes`, and `loader_mode`.
    """
    t0 = time.perf_counter()
    model_path = Path(model_dir)
    target_device = torch.device(device)
    eff_workers = max(1, int(max_workers))
    eff_chunk_bytes = max(1, int(chunk_size_bytes))
    eff_inflight = (
        max(1, int(max_inflight_chunks))
        if max_inflight_chunks is not None
        else max(eff_workers + 4, 20)
    )
    _ = max_inflight_shards  # retained in signature for backwards compatibility

    try:
        # 1. Determine GCS SDK vs local parallel ranged read mode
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
                    f"falling back to local parallel byte-range reads from {model_path}."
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

        thread_local = threading.local()

        def _read_range(shard_name: str, start: int, end_exclusive: int) -> Union[io.BytesIO, bytes, bytearray]:
            if loader_mode == "gcs_sdk_parallel" and gcs_storage is not None and gcs_bucket is not None:
                client = getattr(thread_local, "client", None)
                if client is None:
                    client = gcs_storage.Client()
                    thread_local.client = client
                blob_name = f"{gcs_prefix}/{shard_name}" if gcs_prefix else shard_name
                blob = client.bucket(gcs_bucket).blob(blob_name)
                return _download_gcs_range(blob, start, end_exclusive)
            return _read_local_range(model_path / shard_name, start, end_exclusive)

        # 3. Parse ONLY the tiny safetensors headers across all shards
        header_bytes_total = 0
        shard_slices: List[Tuple[str, List[_TensorSlice]]] = []
        for s_name in shard_names:
            hdr_bytes, slices = _parse_safetensors_header(s_name, _read_range)
            header_bytes_total += hdr_bytes
            shard_slices.append((s_name, slices))

        empty_tensors, range_tasks = _plan_range_tasks(
            shard_slices,
            chunk_size_bytes=eff_chunk_bytes,
        )
        total_payload_bytes = sum(t.nbytes for t in range_tasks)
        total_expected_bytes = header_bytes_total + total_payload_bytes

        if verbose:
            print(
                f"[FastLoader] mode={loader_mode} | shards={len(shard_names)} | "
                f"range_tasks={len(range_tasks)} | chunk_mb={eff_chunk_bytes / (1024**2):.1f} | "
                f"workers={eff_workers} | max_inflight={eff_inflight} | "
                f"total={total_expected_bytes / (1024**3):.2f} GiB | "
                f"target={target_device} ({torch_dtype}) | class={type(model).__name__}"
            )

        bytes_loaded = header_bytes_total
        num_tensors_loaded = 0
        unexpected_keys: List[str] = []

        # Materialize any 0-byte tensors directly (no range GET needed)
        for ts in empty_tensors:
            empty_t = torch.empty(ts.shape, dtype=ts.dtype)
            if _assign_tensor_to_model(
                model,
                ts.key,
                empty_t,
                target_device=target_device,
                torch_dtype=torch_dtype,
                accelerate_setter=accelerate_setter,
            ):
                num_tensors_loaded += 1
            else:
                unexpected_keys.append(ts.key)

        # 4. Stream bounded byte ranges concurrently via sliding window on main thread
        next_log_bytes = max(1, total_expected_bytes // 10)
        pool_workers = min(eff_workers, max(1, len(range_tasks)))

        def _fetch_task(task: _RangeTask) -> Tuple[_RangeTask, Union[io.BytesIO, bytes, bytearray]]:
            raw_obj = _read_range(task.shard_name, task.abs_start, task.abs_end)
            return task, raw_obj

        with ThreadPoolExecutor(max_workers=pool_workers) as executor:
            task_iter = iter(range_tasks)
            pending: set[Future[Tuple[_RangeTask, Union[io.BytesIO, bytes, bytearray]]]] = set()

            def _refill() -> None:
                while len(pending) < eff_inflight:
                    try:
                        nxt = next(task_iter)
                    except StopIteration:
                        break
                    pending.add(executor.submit(_fetch_task, nxt))

            _refill()
            try:
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in done:
                        task, raw_obj = fut.result()
                        mv = _buffer_as_memoryview(raw_obj)
                        bytes_loaded += len(mv)

                        if isinstance(task, _PackedChunkTask):
                            for ts in task.tensors:
                                rel_s = ts.abs_start - task.abs_start
                                rel_e = ts.abs_end - task.abs_start
                                t_cpu = _slice_tensor_from_memoryview(mv, rel_s, rel_e, ts.dtype, ts.shape)
                                assigned = _assign_tensor_to_model(
                                    model,
                                    ts.key,
                                    t_cpu,
                                    target_device=target_device,
                                    torch_dtype=torch_dtype,
                                    accelerate_setter=accelerate_setter,
                                )
                                del t_cpu
                                if assigned:
                                    num_tensors_loaded += 1
                                else:
                                    unexpected_keys.append(ts.key)
                        else:
                            st = task.state
                            if st.buf is None:
                                st.buf = torch.empty(st.tensor.nbytes, dtype=torch.uint8)
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore", UserWarning)
                                part_u8 = torch.frombuffer(mv, dtype=torch.uint8)
                            st.buf[task.rel_offset : task.rel_offset + len(mv)].copy_(part_u8)
                            del part_u8
                            st.received_bytes += len(mv)
                            st.received_parts += 1
                            if st.received_parts == st.total_parts:
                                if st.received_bytes != st.tensor.nbytes:
                                    raise IOError(
                                        f"Split tensor {st.tensor.key!r} size mismatch: "
                                        f"received {st.received_bytes} B, expected {st.tensor.nbytes} B"
                                    )
                                full_t = st.buf.view(st.tensor.dtype).reshape(st.tensor.shape)
                                assigned = _assign_tensor_to_model(
                                    model,
                                    st.tensor.key,
                                    full_t,
                                    target_device=target_device,
                                    torch_dtype=torch_dtype,
                                    accelerate_setter=accelerate_setter,
                                )
                                del full_t
                                st.buf = None
                                if assigned:
                                    num_tensors_loaded += 1
                                else:
                                    unexpected_keys.append(st.tensor.key)

                        mv.release()
                        if isinstance(raw_obj, io.BytesIO):
                            try:
                                raw_obj.close()
                            except BufferError:
                                pass
                        del raw_obj

                        if verbose and (bytes_loaded >= next_log_bytes or bytes_loaded >= total_expected_bytes):
                            dt = max(1e-6, time.perf_counter() - t0)
                            mb_s = (bytes_loaded / (1024.0 * 1024.0)) / dt
                            pct = 100.0 * bytes_loaded / max(1, total_expected_bytes)
                            print(
                                f"[FastLoader] {pct:5.1f}% | {bytes_loaded / (1024**3):.2f}/"
                                f"{total_expected_bytes / (1024**3):.2f} GiB | {mb_s:.1f} MB/s"
                            )
                            while next_log_bytes <= bytes_loaded:
                                next_log_bytes += max(1, total_expected_bytes // 10)

                    _refill()
            except BaseException:
                for f in pending:
                    f.cancel()
                raise

        # 5. Tie embeddings and materialize non-persistent meta buffers (e.g. rotary_emb.inv_freq)
        _ensure_tied_weights(model)
        materialized_buffers = _materialize_remaining_meta_buffers(model, target_device)

        # 6. Strict verification: zero meta parameters or buffers remain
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
            "num_range_requests": int(len(range_tasks)),
            "chunk_size_bytes": int(eff_chunk_bytes),
            "loader_mode": loader_mode,
            "model_class_resolved": type(model).__name__,
            "num_tensors_loaded": int(num_tensors_loaded),
            "unexpected_keys_count": int(len(unexpected_keys)),
            "materialized_meta_buffers": materialized_buffers,
            "device": str(target_device),
            "torch_dtype": str(torch_dtype),
            "max_workers": int(eff_workers),
            "max_inflight_chunks": int(eff_inflight),
            "gcs_model_uri": gcs_model_uri,
        }
        if verbose:
            print(
                f"[FastLoader] DONE in {elapsed:.2f}s | {bytes_loaded / (1024**3):.2f} GiB "
                f"| {throughput_mb_s:.1f} MB/s | mode={loader_mode} | "
                f"range_tasks={len(range_tasks)} | unexpected={len(unexpected_keys)} | "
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
            "max_inflight_chunks": int(eff_inflight),
            "gcs_model_uri": gcs_model_uri,
        }
        return model, telemetry


__all__ = [
    "load_hf_model_fast_from_gcs",
]
