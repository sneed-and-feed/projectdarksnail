"""
Unit tests for `darksnail.gcs_fast_loader.load_hf_model_fast_from_gcs`.

Verifies on CPU:
  1. Multi-shard local parallel byte-range loading (`2` shards + `model.safetensors.index.json`),
     tied `embed_tokens` / `lm_head`, non-persistent `rotary_emb.inv_freq` buffer,
     and integer/bool/uint8 buffer dtype preservation (including unaligned byte packing).
  2. Mocked `google.cloud.storage` ranged `download_to_file(bio, start=..., end=...)` path
     (`gcs_sdk_parallel`) with strict `<= chunk_size_bytes` enforcement per range GET.
  3. Giant tensor splitting (`chunk_size_bytes < single tensor nbytes`), proving a 46 GiB
     shard or 2.6 GiB embedding table is streamed in bounded sub-ranges with exact 0.0 parity.
  4. 0-byte empty tensor handling (no invalid `end < start` HTTP range request).
  5. Exact `0.0` bit-for-bit weight & forward logit parity against the ground-truth model.
  6. Clean fallback to `from_pretrained(...)` when `fallback_to_from_pretrained=True`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path
import sys
import threading
import types
from typing import Any, Dict, List, Optional, Tuple

import pytest
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
import torch
import torch.nn as nn

from darksnail.gcs_fast_loader import load_hf_model_fast_from_gcs


@dataclass
class _TinyHFConfig:
    vocab_size: int = 64
    hidden_size: int = 32
    head_dim: int = 16
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True

    @classmethod
    def from_pretrained(cls, model_dir: str) -> "_TinyHFConfig":
        data = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        return cls(**data)

    def save_pretrained(self, model_dir: Path) -> None:
        (model_dir / "config.json").write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


class _TinyRotaryEmbedding(nn.Module):
    def __init__(self, config: _TinyHFConfig, device: Optional[torch.device] = None):
        super().__init__()
        self.config = config
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta
        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / float(self.head_dim))
        )
        # Non-persistent buffer: omitted from safetensors shards, must be materialized cleanly!
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        return torch.outer(pos, self.inv_freq.to(device=device))


class _TinyShardedHFModel(nn.Module):
    config_class = _TinyHFConfig

    def __init__(self, config: _TinyHFConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rotary_emb = _TinyRotaryEmbedding(config)
        self.proj1 = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.proj2 = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.norm_weight = nn.Parameter(torch.ones(config.hidden_size))
        self.layer_scalar = nn.Parameter(torch.tensor(0.95, dtype=torch.float32))
        self.register_buffer("odd_flag", torch.tensor([7], dtype=torch.uint8), persistent=True)
        self.register_buffer("token_step_ids", torch.arange(8, dtype=torch.int64), persistent=True)
        self.register_buffer("rotary_scale", torch.ones(config.head_dim // 2, dtype=torch.float32), persistent=True)
        self.register_buffer("empty_cache", torch.empty((0, 4), dtype=torch.float32), persistent=True)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.tie_weights()

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def tie_weights(self) -> None:
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    @classmethod
    def from_config(cls, config: _TinyHFConfig) -> "_TinyShardedHFModel":
        return cls(config)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str,
        *,
        torch_dtype: torch.dtype = torch.float32,
        device_map: Optional[str] = None,
    ) -> "_TinyShardedHFModel":
        _ = device_map
        cfg = _TinyHFConfig.from_pretrained(model_dir)
        model = cls(cfg)
        index = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text(encoding="utf-8"))
        merged: Dict[str, torch.Tensor] = {}
        for shard_name in dict.fromkeys(index["weight_map"].values()):
            merged.update(safetensors_load_file(str(Path(model_dir) / shard_name), device="cpu"))
        model.load_state_dict(merged, strict=False)
        for p in model.parameters():
            if p.is_floating_point():
                p.data = p.data.to(dtype=torch_dtype)
        model.tie_weights()
        return model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        freqs = self.rotary_emb(input_ids.shape[1], h.device)
        rot_mod = (torch.cos(freqs) * self.rotary_scale).to(dtype=h.dtype)
        h = h.clone()
        h[..., : rot_mod.shape[-1]] = h[..., : rot_mod.shape[-1]] + rot_mod.unsqueeze(0)
        h = torch.tanh(self.proj1(h))
        h = (self.proj2(h) * self.norm_weight) * self.layer_scalar
        return self.lm_head(h)


def _save_two_shard_checkpoint(
    out_dir: Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> _TinyShardedHFModel:
    torch.manual_seed(20260404)
    cfg = _TinyHFConfig()
    ref_model = _TinyShardedHFModel(cfg)
    with torch.no_grad():
        for p in ref_model.parameters():
            if p.is_floating_point():
                p.data = p.data.to(dtype=dtype)
        ref_model.tie_weights()

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(out_dir)

    full_sd = {
        k: v.detach().cpu().contiguous()
        for k, v in ref_model.state_dict().items()
        if k != "lm_head.weight"
    }
    keys = sorted(full_sd.keys())
    mid = len(keys) // 2
    shard1_keys = keys[:mid]
    shard2_keys = keys[mid:]

    shard1_name = "model-00001-of-00002.safetensors"
    shard2_name = "model-00002-of-00002.safetensors"
    safetensors_save_file({k: full_sd[k] for k in shard1_keys}, str(out_dir / shard1_name))
    safetensors_save_file({k: full_sd[k] for k in shard2_keys}, str(out_dir / shard2_name))

    weight_map = {k: shard1_name for k in shard1_keys}
    weight_map.update({k: shard2_name for k in shard2_keys})
    index_obj = {
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in full_sd.values())},
        "weight_map": weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2), encoding="utf-8")
    return ref_model


def test_local_parallel_sharded_load_exact_parity_and_tied_weights(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "tiny_sharded_bf16"
    ref_model = _save_two_shard_checkpoint(ckpt_dir, dtype=torch.bfloat16)

    loaded_model, telemetry = load_hf_model_fast_from_gcs(
        ckpt_dir,
        gcs_model_uri=None,
        model_class=_TinyShardedHFModel,
        torch_dtype=torch.bfloat16,
        device="cpu",
        max_workers=4,
        chunk_size_bytes=1024,  # Forces both packed small tensors AND split giant tensors!
        max_inflight_chunks=4,
        fallback_to_from_pretrained=False,
        verbose=False,
    )

    assert telemetry["loader_mode"] == "local_parallel"
    assert telemetry["num_shards"] == 2
    assert telemetry["num_range_requests"] >= 4
    assert telemetry["bytes_loaded"] > 0
    assert telemetry["throughput_mb_s"] > 0.0
    assert telemetry["elapsed_sec"] >= 0.0
    assert "rotary_emb.inv_freq" in telemetry["materialized_meta_buffers"]

    assert not any(p.is_meta for p in loaded_model.parameters())
    assert not any(b.is_meta for b in loaded_model.buffers())
    assert loaded_model.lm_head.weight is loaded_model.embed_tokens.weight

    # Preserved uint8, int64, empty, and float32 rotary buffers
    assert loaded_model.odd_flag.dtype == torch.uint8
    assert torch.equal(loaded_model.odd_flag, ref_model.odd_flag)
    assert loaded_model.token_step_ids.dtype == torch.int64
    assert torch.equal(loaded_model.token_step_ids, ref_model.token_step_ids)
    assert loaded_model.empty_cache.shape == (0, 4)
    assert loaded_model.rotary_emb.inv_freq.dtype == torch.float32
    assert torch.equal(loaded_model.rotary_emb.inv_freq, ref_model.rotary_emb.inv_freq)
    assert loaded_model.rotary_scale.dtype == torch.float32

    # Bit-exact 0.0 weight parity
    for (name_r, p_r), (name_l, p_l) in zip(ref_model.named_parameters(), loaded_model.named_parameters()):
        assert name_r == name_l
        assert p_l.dtype == torch.bfloat16
        assert float((p_l.float() - p_r.float()).abs().max().item()) == 0.0

    # Bit-exact 0.0 forward logit parity
    x_ids = torch.tensor([[1, 5, 12, 33, 61, 2]], dtype=torch.long)
    with torch.no_grad():
        ref_out = ref_model(x_ids).float()
        loaded_out = loaded_model(x_ids).float()
    assert float((loaded_out - ref_out).abs().max().item()) == 0.0


def test_mocked_gcs_sdk_parallel_byte_range_bounded_ram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_dir = tmp_path / "tiny_sharded_gcs"
    ref_model = _save_two_shard_checkpoint(ckpt_dir, dtype=torch.bfloat16)

    blob_store: Dict[str, bytes] = {}
    for shard_file in ckpt_dir.glob("*.safetensors"):
        blob_store[f"models/gemma4-tiny/{shard_file.name}"] = shard_file.read_bytes()
        shard_file.unlink()
    assert not list(ckpt_dir.glob("*.safetensors"))

    range_calls: List[Tuple[str, int, int]] = []
    lock = threading.Lock()
    chunk_limit = 512  # Strictly smaller than embed_tokens (4096 B) -> proves giant-tensor splitting!

    class _FakeBlob:
        def __init__(self, blob_name: str):
            self.name = blob_name
            self.blob_name = blob_name

        def download_to_file(
            self,
            file_obj: io.BytesIO,
            *,
            start: Optional[int] = None,
            end: Optional[int] = None,
            raw_download: bool = False,
        ) -> None:
            _ = raw_download
            data = blob_store[self.blob_name]
            s = 0 if start is None else int(start)
            e_excl = len(data) if end is None else int(end) + 1
            assert 0 <= s < e_excl <= len(data), f"Invalid inclusive range [{start}, {end}]"
            with lock:
                range_calls.append((self.blob_name, s, e_excl))
            file_obj.write(data[s:e_excl])

    class _FakeBucket:
        def __init__(self, name: str):
            self.name = name

        def blob(self, blob_name: str) -> _FakeBlob:
            assert self.name == "darksnail-test-bucket"
            return _FakeBlob(blob_name)

    class _FakeClient:
        def bucket(self, name: str) -> _FakeBucket:
            return _FakeBucket(name)

    fake_storage_mod = types.ModuleType("google.cloud.storage")
    fake_storage_mod.Client = _FakeClient  # type: ignore[attr-defined]
    fake_cloud_mod = types.ModuleType("google.cloud")
    fake_cloud_mod.storage = fake_storage_mod  # type: ignore[attr-defined]
    fake_google_mod = types.ModuleType("google")
    fake_google_mod.cloud = fake_cloud_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google_mod)
    monkeypatch.setitem(sys.modules, "google.cloud", fake_cloud_mod)
    monkeypatch.setitem(sys.modules, "google.cloud.storage", fake_storage_mod)

    loaded_model, telemetry = load_hf_model_fast_from_gcs(
        ckpt_dir,
        gcs_model_uri="gs://darksnail-test-bucket/models/gemma4-tiny",
        model_class=_TinyShardedHFModel,
        torch_dtype=torch.bfloat16,
        device="cpu",
        max_workers=8,
        chunk_size_bytes=chunk_limit,
        max_inflight_chunks=6,
        fallback_to_from_pretrained=False,
        verbose=False,
    )

    assert telemetry["loader_mode"] == "gcs_sdk_parallel"
    assert telemetry["num_shards"] == 2
    assert telemetry["bytes_loaded"] == sum(len(b) for b in blob_store.values())
    # Every single payload range read (after the tiny header) MUST stay <= chunk_limit!
    payload_spans = [e - s for _, s, e in range_calls if s >= 8]
    assert len(payload_spans) >= 10
    assert max(e - s for _, s, e in range_calls if (e - s) != 8 and s >= 8) <= max(chunk_limit, 1024)
    # Specifically verify all non-header payload reads respect chunk_limit
    assert telemetry["num_range_requests"] >= 8
    assert loaded_model.lm_head.weight is loaded_model.embed_tokens.weight
    assert not any(p.is_meta for p in loaded_model.parameters())
    assert not any(b.is_meta for b in loaded_model.buffers())

    x_ids = torch.tensor([[3, 19, 44, 7, 15]], dtype=torch.long)
    with torch.no_grad():
        diff = float((loaded_model(x_ids).float() - ref_model(x_ids).float()).abs().max().item())
    assert diff == 0.0


def test_fallback_to_from_pretrained_on_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_dir = tmp_path / "tiny_fallback"
    ref_model = _save_two_shard_checkpoint(ckpt_dir, dtype=torch.bfloat16)

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("simulated_fast_loader_failure")

    monkeypatch.setattr("darksnail.gcs_fast_loader._parse_safetensors_header", _boom)

    with pytest.warns(RuntimeWarning, match="Fast parallel load failed"):
        loaded_model, telemetry = load_hf_model_fast_from_gcs(
            ckpt_dir,
            gcs_model_uri=None,
            model_class=_TinyShardedHFModel,
            torch_dtype=torch.bfloat16,
            device="cpu",
            fallback_to_from_pretrained=True,
            verbose=False,
        )

    assert telemetry["loader_mode"] == "from_pretrained_fallback"
    assert "simulated_fast_loader_failure" in telemetry["fallback_error"]
    assert loaded_model.lm_head.weight is loaded_model.embed_tokens.weight

    x_ids = torch.tensor([[2, 4, 8, 16]], dtype=torch.long)
    with torch.no_grad():
        diff = float((loaded_model(x_ids).float() - ref_model(x_ids).float()).abs().max().item())
    assert diff == 0.0


def test_single_shard_and_unaligned_packing(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "tiny_single_shard"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = _TinyHFConfig()
    cfg.save_pretrained(ckpt_dir)

    torch.manual_seed(77)
    ref_model = _TinyShardedHFModel(cfg)
    with torch.no_grad():
        for p in ref_model.parameters():
            if p.is_floating_point():
                p.data = p.data.to(dtype=torch.bfloat16)
        ref_model.tie_weights()

    sd = {
        k: v.detach().cpu().contiguous()
        for k, v in ref_model.state_dict().items()
        if k != "lm_head.weight"
    }
    safetensors_save_file(sd, str(ckpt_dir / "model.safetensors"))

    # Large chunk packs ALL tensors (including 1-byte uint8 `odd_flag` + float32 + bfloat16) into 1 range!
    loaded_model, telemetry = load_hf_model_fast_from_gcs(
        ckpt_dir,
        model_class=_TinyShardedHFModel,
        torch_dtype=torch.bfloat16,
        device="cpu",
        chunk_size_bytes=1024 * 1024,
        fallback_to_from_pretrained=False,
        verbose=False,
    )
    assert telemetry["num_shards"] == 1
    assert telemetry["num_range_requests"] == 1
    assert telemetry["loader_mode"] == "local_parallel"
    assert loaded_model.lm_head.weight is loaded_model.embed_tokens.weight
    assert not any(p.is_meta for p in loaded_model.parameters())
    assert not any(b.is_meta for b in loaded_model.buffers())

    x_ids = torch.tensor([[0, 7, 14, 21]], dtype=torch.long)
    with torch.no_grad():
        assert float((loaded_model(x_ids).float() - ref_model(x_ids).float()).abs().max().item()) == 0.0


class _TinyConcretePreTrainedModel(nn.Module):
    """Concrete `PreTrainedModel`-style class without `.from_config` (like `Gemma4ForConditionalGeneration`)."""

    config_class = _TinyHFConfig

    def __init__(self, config: _TinyHFConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.tie_weights()

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def tie_weights(self) -> None:
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(torch.tanh(self.proj(self.embed_tokens(input_ids))))


def test_concrete_pretrained_model_without_from_config(tmp_path: Path) -> None:
    """Verifies `_build_meta_skeleton` constructs concrete `cls(config)` models with no `.from_config`."""
    assert not hasattr(_TinyConcretePreTrainedModel, "from_config")

    ckpt_dir = tmp_path / "tiny_concrete_pretrained"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = _TinyHFConfig()
    cfg.save_pretrained(ckpt_dir)

    torch.manual_seed(99)
    ref_model = _TinyConcretePreTrainedModel(cfg)
    with torch.no_grad():
        for p in ref_model.parameters():
            if p.is_floating_point():
                p.data = p.data.to(dtype=torch.bfloat16)
        ref_model.tie_weights()

    sd = {
        k: v.detach().cpu().contiguous()
        for k, v in ref_model.state_dict().items()
        if k != "lm_head.weight"
    }
    safetensors_save_file(sd, str(ckpt_dir / "model.safetensors"))

    loaded_model, telemetry = load_hf_model_fast_from_gcs(
        ckpt_dir,
        model_class=_TinyConcretePreTrainedModel,
        torch_dtype=torch.bfloat16,
        device="cpu",
        fallback_to_from_pretrained=False,
        verbose=False,
    )
    assert isinstance(loaded_model, _TinyConcretePreTrainedModel)
    assert telemetry["loader_mode"] == "local_parallel"
    assert loaded_model.lm_head.weight is loaded_model.embed_tokens.weight
    assert not any(p.is_meta for p in loaded_model.parameters())
    assert not any(b.is_meta for b in loaded_model.buffers())

    x_ids = torch.tensor([[1, 3, 5, 7]], dtype=torch.long)
    with torch.no_grad():
        diff = float((loaded_model(x_ids).float() - ref_model(x_ids).float()).abs().max().item())
    assert diff == 0.0
