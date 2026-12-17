"""
darksnail.cold_kv: 100% Lossless 3-Tier Cold-KV Cache for Gemma 4 31B Global Layers.

Breaks Project DarkSnail past its HBM-only sequence ceiling (`MAX_S = 16,384`) up to
`64K-256K+` tokens on a single GPU by combining:

1. Tier 1 — Fixed-capacity device (GPU/CPU) CLOCK LRU Slab (`ClockLRUSlab`):
   - Bounded `slab_blocks` slots with compact O(1) metadata (`block_to_slot`,
     `slot_to_block`, `ref_bit`, `clock_hand`, `pinned_mask`).
   - Sink block 0 and local sliding-window blocks can be pinned so they are never
     evicted. Guaranteed bounded CLOCK scan (zero risk of infinite loop even when
     all slots are pinned).
   - Native support for Gemma 4 `attention_k_eq_v=True` (storing `K` once per layer
     instead of duplicating `K` and `V`, cutting KV footprint in half) as well as
     standard separate `K, V` (`k_eq_v=False`).

2. Tier 2 — Pageable or pinned Host RAM cold store:
   - Write-through on prefill and token append so decode eviction is pure slot
     overwrite (zero D2H flushes during decode).

3. Tier 3 — Zero-Copy Read-Only `mmap` `.state` cold store:
   - `save_cold_state(path)` writes a 64-byte aligned binary snapshot.
   - `TieredColdKVCache.from_mmap_state(path, ...)` maps it via `mmap.ACCESS_READ`
     (non-writable views), guaranteeing strictly `0` bytes written to SSD during
     decode (`ssd_bytes_written == 0`).

4. Coalesced Contiguous Run Gather (`fetch_blocks`) & Exact Decode Attention
   (`attend_tiered_cold_kv_decode`):
   - Merges adjacent missed block IDs into contiguous runs `(start_block, run_len)`
     before reading from Host RAM or RO `mmap` into the Tier-1 CLOCK slab.
   - Delivers bit-for-bit gather parity (`atol=0`) and exact decode attention parity
     (`< 1e-6` in fp32 / exact bf16) against full in-memory HBM KV.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import mmap
import os
from pathlib import Path
import struct
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

try:
    from .gemma4 import GLOBAL_LAYER_INDICES
except ImportError:
    GLOBAL_LAYER_INDICES = (5, 11, 17, 23, 29, 35, 41, 47, 53, 59)


DEFAULT_BLOCK_SIZE: int = 128
DEFAULT_NUM_KV_HEADS: int = 4
DEFAULT_HEAD_DIM: int = 512

_STATE_MAGIC: bytes = b"DSCKV001"
_STATE_ALIGNMENT: int = 64

_DTYPE_TO_NAME: Dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float64: "float64",
    torch.int8: "int8",
    torch.uint8: "uint8",
}

_NAME_TO_DTYPE: Dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_NAME.items()}

_DTYPE_TO_NP_STORAGE: Dict[torch.dtype, np.dtype] = {
    torch.float32: np.dtype("<f4"),
    torch.float16: np.dtype("<f2"),
    torch.bfloat16: np.dtype("<u2"),  # Raw IEEE-754 bf16 bits stored as uint16
    torch.float64: np.dtype("<f8"),
    torch.int8: np.dtype("i1"),
    torch.uint8: np.dtype("u1"),
}


def _torch_to_storage_numpy(t: torch.Tensor) -> np.ndarray:
    """Converts a contiguous CPU tensor to a storage-compatible NumPy view (raw uint16 for bf16)."""
    t_cpu = t.detach().to(device="cpu").contiguous()
    np_dt = _DTYPE_TO_NP_STORAGE[t_cpu.dtype]
    if t_cpu.dtype == torch.bfloat16:
        return t_cpu.view(torch.uint16).numpy().astype(np_dt, copy=False)
    return t_cpu.numpy().astype(np_dt, copy=False)


def _storage_numpy_to_torch(arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    """Converts a storage NumPy slice (possibly read-only mmap) into a writable CPU torch.Tensor."""
    # Explicit writable contiguous copy decouples from read-only mmap memory with zero warnings.
    copied = np.array(arr, copy=True, order="C")
    if dtype == torch.bfloat16:
        return torch.from_numpy(copied.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(copied).to(dtype=dtype)


def _align_up(offset: int, alignment: int = _STATE_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def coalesce_block_runs(block_ids: Sequence[int]) -> List[Tuple[int, int]]:
    """
    Deduplicates and sorts `block_ids` ascending, then merges adjacent block IDs into
    contiguous `(start_block, run_length)` runs.

    Example:
        `[10, 0, 11, 1, 2, 12]` -> `[(0, 3), (10, 3)]`
    """
    if len(block_ids) == 0:
        return []
    unique_sorted = sorted({int(b) for b in block_ids})
    runs: List[Tuple[int, int]] = []
    run_start = unique_sorted[0]
    run_len = 1
    for b in unique_sorted[1:]:
        if b == run_start + run_len:
            run_len += 1
        else:
            runs.append((run_start, run_len))
            run_start = b
            run_len = 1
    runs.append((run_start, run_len))
    return runs


@dataclass
class ColdKVTelemetry:
    """Exact residency, transfer, coalescing, and write-immutability telemetry."""

    hits: int = 0
    misses: int = 0
    evictions: int = 0
    bytes_transferred: int = 0
    contiguous_runs: int = 0
    missed_blocks_fetched: int = 0
    ssd_bytes_written: int = 0
    fetch_calls: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return float(self.hits) / float(total) if total > 0 else 0.0

    @property
    def coalesce_ratio(self) -> float:
        """Mean missed blocks per contiguous transfer run (>= 1.0; higher is better)."""
        if self.contiguous_runs <= 0:
            return 1.0
        return float(self.missed_blocks_fetched) / float(self.contiguous_runs)

    @property
    def coalescing_efficiency(self) -> float:
        """Fraction of block transfers eliminated by run coalescing: `1 - runs / misses`."""
        if self.missed_blocks_fetched <= 0:
            return 0.0
        return max(
            0.0,
            1.0 - (float(self.contiguous_runs) / float(self.missed_blocks_fetched)),
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["hit_rate"] = self.hit_rate
        d["coalesce_ratio"] = self.coalesce_ratio
        d["coalescing_efficiency"] = self.coalescing_efficiency
        return d

    def merge_from(self, other: "ColdKVTelemetry") -> None:
        self.hits += other.hits
        self.misses += other.misses
        self.evictions += other.evictions
        self.bytes_transferred += other.bytes_transferred
        self.contiguous_runs += other.contiguous_runs
        self.missed_blocks_fetched += other.missed_blocks_fetched
        self.ssd_bytes_written += other.ssd_bytes_written
        self.fetch_calls += other.fetch_calls


class ClockLRUSlab:
    """
    Fixed-capacity Tier-1 device (GPU/CPU) CLOCK LRU KV slab for a single Global layer.

    Stores resident KV blocks in contiguous device buffers:
      - `k_slab`: `(slab_blocks, H_kv, block_size, head_dim)`
      - `v_slab`: `None` when `k_eq_v=True`, else `(slab_blocks, H_kv, block_size, head_dim)`

    Metadata is compact and O(1):
      - `block_to_slot`: `int32` array mapping `block_id -> slot` (`-1` if absent)
      - `slot_to_block`: `int32` array mapping `slot -> block_id` (`-1` if empty)
      - `ref_bit`: `uint8` second-chance reference bit per slot
      - `pinned_mask`: `bool` mask preventing eviction of pinned slots (sink/local window)
      - `clock_hand`: current CLOCK scan pointer in `[0, slab_blocks)`
    """

    def __init__(
        self,
        slab_blocks: int,
        num_kv_heads: int = DEFAULT_NUM_KV_HEADS,
        block_size: int = DEFAULT_BLOCK_SIZE,
        head_dim: int = DEFAULT_HEAD_DIM,
        dtype: torch.dtype = torch.float32,
        device: Union[str, torch.device] = "cpu",
        k_eq_v: bool = True,
        initial_block_capacity: int = 1024,
    ) -> None:
        if int(slab_blocks) < 1:
            raise ValueError(f"slab_blocks must be >= 1, got {slab_blocks}")
        if int(block_size) < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if dtype not in _DTYPE_TO_NAME:
            raise ValueError(f"Unsupported dtype for ClockLRUSlab: {dtype}")

        self.slab_blocks = int(slab_blocks)
        self.num_kv_heads = int(num_kv_heads)
        self.block_size = int(block_size)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = torch.device(device)
        self.k_eq_v = bool(k_eq_v)

        cap = max(int(initial_block_capacity), self.slab_blocks, 16)
        self.block_to_slot: np.ndarray = np.full((cap,), -1, dtype=np.int32)
        self.slot_to_block: np.ndarray = np.full((self.slab_blocks,), -1, dtype=np.int32)
        self.ref_bit: np.ndarray = np.zeros((self.slab_blocks,), dtype=np.uint8)
        self.pinned_mask: np.ndarray = np.zeros((self.slab_blocks,), dtype=np.bool_)
        self.pinned_block_ids: Set[int] = set()
        self.clock_hand: int = 0
        self._next_free_slot: int = 0

        slab_shape = (self.slab_blocks, self.num_kv_heads, self.block_size, self.head_dim)
        self.k_slab: torch.Tensor = torch.zeros(slab_shape, dtype=self.dtype, device=self.device)
        self.v_slab: Optional[torch.Tensor] = (
            None
            if self.k_eq_v
            else torch.zeros(slab_shape, dtype=self.dtype, device=self.device)
        )

    @property
    def num_resident(self) -> int:
        return int(np.count_nonzero(self.slot_to_block >= 0))

    @property
    def num_pinned_slots(self) -> int:
        return int(np.count_nonzero(self.pinned_mask))

    @property
    def bytes_per_block(self) -> int:
        elem_bytes = torch.tensor([], dtype=self.dtype).element_size()
        per_tensor = self.num_kv_heads * self.block_size * self.head_dim * elem_bytes
        return per_tensor if self.k_eq_v else 2 * per_tensor

    def _ensure_block_capacity(self, block_id: int) -> None:
        if block_id < self.block_to_slot.shape[0]:
            return
        new_cap = max(self.block_to_slot.shape[0] * 2, block_id + 1)
        grown = np.full((new_cap,), -1, dtype=np.int32)
        grown[: self.block_to_slot.shape[0]] = self.block_to_slot
        self.block_to_slot = grown

    def lookup(self, block_id: int, touch: bool = True) -> int:
        """Returns resident slot index or `-1` on miss. Sets `ref_bit=1` on hit when `touch=True`."""
        b = int(block_id)
        if b < 0 or b >= self.block_to_slot.shape[0]:
            return -1
        slot = int(self.block_to_slot[b])
        if slot >= 0 and touch:
            self.ref_bit[slot] = 1
        return slot

    def is_resident(self, block_id: int) -> bool:
        return self.lookup(block_id, touch=False) >= 0

    def pin_block(self, block_id: int) -> None:
        b = int(block_id)
        if b < 0:
            return
        self.pinned_block_ids.add(b)
        slot = self.lookup(b, touch=False)
        if slot >= 0:
            self.pinned_mask[slot] = True
            self.ref_bit[slot] = 1

    def unpin_block(self, block_id: int) -> None:
        b = int(block_id)
        self.pinned_block_ids.discard(b)
        slot = self.lookup(b, touch=False)
        if slot >= 0:
            self.pinned_mask[slot] = False

    def set_pinned_blocks(self, block_ids: Sequence[int]) -> None:
        new_pins = {int(b) for b in block_ids if int(b) >= 0}
        self.pinned_block_ids = new_pins
        self.pinned_mask[:] = False
        for b in new_pins:
            slot = self.lookup(b, touch=False)
            if slot >= 0:
                self.pinned_mask[slot] = True
                self.ref_bit[slot] = 1

    def allocate_slot(
        self,
        block_id: int,
        protected_slots: Optional[Set[int]] = None,
    ) -> Tuple[int, bool]:
        """
        Allocates or evicts a slot for `block_id` using bounded CLOCK LRU scan.

        Guarantees termination in at most `2 * slab_blocks` iterations:
        - Pinned slots (`pinned_mask[s] == True`) and `protected_slots` are NEVER evicted.
        - If all slots are pinned or protected, raises `RuntimeError` immediately instead
          of looping forever.

        Returns:
            `(slot_index, did_evict)`
        """
        b = int(block_id)
        self._ensure_block_capacity(b)
        existing = int(self.block_to_slot[b])
        if existing >= 0:
            self.ref_bit[existing] = 1
            if b in self.pinned_block_ids:
                self.pinned_mask[existing] = True
            return existing, False

        # Fast path: claim an unused free slot before running CLOCK eviction
        if self._next_free_slot < self.slab_blocks:
            slot = self._next_free_slot
            self._next_free_slot += 1
            self.slot_to_block[slot] = b
            self.block_to_slot[b] = slot
            self.ref_bit[slot] = 1
            self.pinned_mask[slot] = b in self.pinned_block_ids
            return slot, False

        # Bounded CLOCK scan: at most 2 full sweeps (1st clears ref_bit, 2nd evicts)
        prot = protected_slots if protected_slots is not None else ()
        M = self.slab_blocks
        hand = self.clock_hand
        found_slot = -1
        saw_evictable = False

        for step in range(2 * M):
            if step == M and not saw_evictable:
                break
            if self.pinned_mask[hand] or (hand in prot):
                hand = (hand + 1) % M
                continue
            saw_evictable = True
            if self.ref_bit[hand] == 0:
                found_slot = hand
                self.clock_hand = (hand + 1) % M
                break
            self.ref_bit[hand] = 0
            hand = (hand + 1) % M

        if found_slot < 0:
            raise RuntimeError(
                f"ClockLRUSlab cannot evict a slot for block {b}: "
                f"all {M} slots are pinned ({self.num_pinned_slots}) or protected ({len(prot)})."
            )

        old_block = int(self.slot_to_block[found_slot])
        if old_block >= 0 and old_block < self.block_to_slot.shape[0]:
            self.block_to_slot[old_block] = -1

        self.slot_to_block[found_slot] = b
        self.block_to_slot[b] = found_slot
        self.ref_bit[found_slot] = 1
        self.pinned_mask[found_slot] = b in self.pinned_block_ids
        return found_slot, True

    def write_slot(
        self,
        slot: int,
        k_block: torch.Tensor,
        v_block: Optional[torch.Tensor] = None,
    ) -> None:
        """Copies a single block `(H_kv, block_size, head_dim)` into `slot`."""
        self.k_slab[slot].copy_(k_block, non_blocking=(self.device.type == "cuda"))
        if not self.k_eq_v:
            if v_block is None:
                raise ValueError("v_block is required when k_eq_v=False")
            assert self.v_slab is not None
            self.v_slab[slot].copy_(v_block, non_blocking=(self.device.type == "cuda"))

    def reset(self) -> None:
        self.block_to_slot[:] = -1
        self.slot_to_block[:] = -1
        self.ref_bit[:] = 0
        self.pinned_mask[:] = False
        self.clock_hand = 0
        self._next_free_slot = 0


class _LayerColdStore:
    """Internal per-layer Tier-2 Host RAM and/or Tier-3 RO mmap cold store."""

    def __init__(
        self,
        num_kv_heads: int,
        block_size: int,
        head_dim: int,
        dtype: torch.dtype,
        k_eq_v: bool,
        pin_host_memory: bool = False,
    ) -> None:
        self.num_kv_heads = int(num_kv_heads)
        self.block_size = int(block_size)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.k_eq_v = bool(k_eq_v)
        self.pin_host_memory = bool(pin_host_memory and torch.cuda.is_available())

        self.seq_len: int = 0
        self.num_blocks: int = 0

        # Tier-2 Host RAM backing (block-major: (cap_blocks, H_kv, block_size, head_dim))
        self.host_k: Optional[torch.Tensor] = None
        self.host_v: Optional[torch.Tensor] = None

        # Tier-3 RO mmap prefix backing (read-only numpy array view over mmap.ACCESS_READ)
        self.mmap_num_blocks: int = 0
        self.mmap_k: Optional[np.ndarray] = None
        self.mmap_v: Optional[np.ndarray] = None

    def _alloc_host(self, capacity_blocks: int) -> torch.Tensor:
        shape = (capacity_blocks, self.num_kv_heads, self.block_size, self.head_dim)
        t = torch.zeros(shape, dtype=self.dtype, device="cpu")
        if self.pin_host_memory:
            t = t.pin_memory()
        return t

    def _ensure_host_blocks(self, required_host_blocks: int) -> None:
        if required_host_blocks <= 0:
            return
        cur_cap = 0 if self.host_k is None else int(self.host_k.shape[0])
        if required_host_blocks <= cur_cap:
            return
        new_cap = max(required_host_blocks, max(16, cur_cap * 2))
        new_k = self._alloc_host(new_cap)
        if self.host_k is not None and cur_cap > 0:
            new_k[:cur_cap].copy_(self.host_k)
        self.host_k = new_k
        if not self.k_eq_v:
            new_v = self._alloc_host(new_cap)
            if self.host_v is not None and cur_cap > 0:
                new_v[:cur_cap].copy_(self.host_v)
            self.host_v = new_v

    def set_mmap_prefix(
        self,
        seq_len: int,
        mmap_k: np.ndarray,
        mmap_v: Optional[np.ndarray] = None,
    ) -> None:
        self.mmap_k = mmap_k
        self.mmap_v = mmap_v
        self.mmap_num_blocks = int(mmap_k.shape[0])
        self.num_blocks = self.mmap_num_blocks
        self.seq_len = int(seq_len)
        self.host_k = None
        self.host_v = None

    def write_prefill(self, k_cpu: torch.Tensor, v_cpu: Optional[torch.Tensor]) -> int:
        """Writes `(H_kv, S, D)` CPU tensors into block-major Host RAM storage."""
        if self.mmap_k is not None:
            raise RuntimeError("Cannot overwrite a read-only mmap-backed cold store with prefill_layer.")
        H_kv, S, D = k_cpu.shape
        if H_kv != self.num_kv_heads or D != self.head_dim:
            raise ValueError(
                f"Expected KV shape ({self.num_kv_heads}, S, {self.head_dim}), got {tuple(k_cpu.shape)}"
            )
        RB = self.block_size
        NB = (S + RB - 1) // RB if S > 0 else 0
        self.seq_len = S
        self.num_blocks = NB
        if NB == 0:
            return 0

        self._ensure_host_blocks(NB)
        assert self.host_k is not None

        pad_len = NB * RB - S
        if pad_len > 0:
            k_pad = F.pad(k_cpu, (0, 0, 0, pad_len), value=0.0)
        else:
            k_pad = k_cpu
        k_blocks = k_pad.reshape(H_kv, NB, RB, D).permute(1, 0, 2, 3).contiguous()
        self.host_k[:NB].copy_(k_blocks)

        if not self.k_eq_v:
            if v_cpu is None:
                raise ValueError("v tensor is required when k_eq_v=False")
            assert self.host_v is not None
            v_pad = F.pad(v_cpu, (0, 0, 0, pad_len), value=0.0) if pad_len > 0 else v_cpu
            v_blocks = v_pad.reshape(H_kv, NB, RB, D).permute(1, 0, 2, 3).contiguous()
            self.host_v[:NB].copy_(v_blocks)

        return NB

    def append_tokens(
        self,
        k_new_cpu: torch.Tensor,
        v_new_cpu: Optional[torch.Tensor],
    ) -> List[int]:
        """
        Appends `(H_kv, S_new, D)` tokens to Host RAM (or in-RAM tail overlay if mmap-backed,
        writing 0 bytes to the mmap file). Returns list of touched/created block IDs.
        """
        H_kv, S_new, D = k_new_cpu.shape
        if H_kv != self.num_kv_heads or D != self.head_dim:
            raise ValueError(
                f"Expected KV shape ({self.num_kv_heads}, S_new, {self.head_dim}), got {tuple(k_new_cpu.shape)}"
            )
        if S_new == 0:
            return []
        if not self.k_eq_v and v_new_cpu is None:
            raise ValueError("v_new tensor is required when k_eq_v=False")

        RB = self.block_size
        old_seq = self.seq_len
        new_seq = old_seq + S_new
        new_nb = (new_seq + RB - 1) // RB

        # If the final mmap block was partial and we are appending into it, copy ONLY that
        # partial tail block into the RAM overlay so the mmap file remains 100% untouched.
        if self.mmap_num_blocks > 0 and (old_seq % RB != 0) and (old_seq // RB == self.mmap_num_blocks - 1):
            tail_blk = self.mmap_num_blocks - 1
            k_tail, v_tail = self.read_contiguous_run(tail_blk, 1)
            self.mmap_num_blocks -= 1
            if self.mmap_k is not None:
                self.mmap_k = self.mmap_k[: self.mmap_num_blocks]
            if self.mmap_v is not None:
                self.mmap_v = self.mmap_v[: self.mmap_num_blocks]
            self._ensure_host_blocks(1)
            assert self.host_k is not None
            self.host_k[0].copy_(k_tail[0])
            if not self.k_eq_v and self.host_v is not None and v_tail is not None:
                self.host_v[0].copy_(v_tail[0])

        req_host = new_nb - self.mmap_num_blocks
        self._ensure_host_blocks(req_host)
        assert self.host_k is not None

        touched: List[int] = []
        pos = old_seq
        src_off = 0
        while src_off < S_new:
            blk = pos // RB
            blk_off = pos % RB
            take = min(RB - blk_off, S_new - src_off)
            h_idx = blk - self.mmap_num_blocks
            self.host_k[h_idx, :, blk_off : blk_off + take, :].copy_(
                k_new_cpu[:, src_off : src_off + take, :]
            )
            if not self.k_eq_v:
                assert self.host_v is not None and v_new_cpu is not None
                self.host_v[h_idx, :, blk_off : blk_off + take, :].copy_(
                    v_new_cpu[:, src_off : src_off + take, :]
                )
            touched.append(blk)
            pos += take
            src_off += take

        self.seq_len = new_seq
        self.num_blocks = new_nb
        return touched

    def read_contiguous_run(
        self,
        start_block: int,
        run_len: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Reads a contiguous block run `[start_block, start_block + run_len)` from
        Tier-3 RO mmap and/or Tier-2 Host RAM into CPU tensors of shape
        `(run_len, H_kv, block_size, head_dim)`. Never writes to disk.
        """
        end_block = start_block + run_len
        if start_block < 0 or end_block > self.num_blocks:
            raise IndexError(
                f"Block run [{start_block}, {end_block}) out of bounds for num_blocks={self.num_blocks}"
            )

        mm_n = self.mmap_num_blocks
        if end_block <= mm_n:
            assert self.mmap_k is not None
            k_run = _storage_numpy_to_torch(self.mmap_k[start_block:end_block], self.dtype)
            v_run = (
                None
                if self.k_eq_v
                else _storage_numpy_to_torch(
                    self.mmap_v[start_block:end_block], self.dtype  # type: ignore[index]
                )
            )
            return k_run, v_run

        if start_block >= mm_n:
            assert self.host_k is not None
            hs = start_block - mm_n
            he = end_block - mm_n
            k_run = self.host_k[hs:he]
            v_run = None if self.k_eq_v else self.host_v[hs:he]  # type: ignore[index]
            return k_run, v_run

        # Straddles mmap prefix and RAM tail overlay
        assert self.mmap_k is not None and self.host_k is not None
        k_mm = _storage_numpy_to_torch(self.mmap_k[start_block:mm_n], self.dtype)
        k_ram = self.host_k[: end_block - mm_n]
        k_run = torch.cat([k_mm, k_ram], dim=0)
        if self.k_eq_v:
            return k_run, None
        assert self.mmap_v is not None and self.host_v is not None
        v_mm = _storage_numpy_to_torch(self.mmap_v[start_block:mm_n], self.dtype)
        v_ram = self.host_v[: end_block - mm_n]
        return k_run, torch.cat([v_mm, v_ram], dim=0)

    def valid_tokens_in_block(self, block_id: int) -> int:
        if block_id < 0 or block_id >= self.num_blocks:
            raise IndexError(f"block_id {block_id} out of range [0, {self.num_blocks})")
        if block_id < self.num_blocks - 1:
            return self.block_size
        rem = self.seq_len % self.block_size
        return self.block_size if rem == 0 else rem


class TieredColdKVCache:
    """
    100% Lossless 3-Tier Cold-KV Cache (`Device CLOCK LRU Slab + Host RAM + RO mmap`)
    for Gemma 4 31B's 10 Global Layers (`[5, 11, 17, 23, 29, 35, 41, 47, 53, 59]`).
    """

    def __init__(
        self,
        layer_indices: Sequence[int] = GLOBAL_LAYER_INDICES,
        num_kv_heads: int = DEFAULT_NUM_KV_HEADS,
        head_dim: int = DEFAULT_HEAD_DIM,
        block_size: int = DEFAULT_BLOCK_SIZE,
        slab_blocks: int = 64,
        k_eq_v: bool = True,
        dtype: torch.dtype = torch.float32,
        device: Union[str, torch.device] = "cpu",
        pin_host_memory: bool = False,
        pinned_blocks: Sequence[int] = (0,),
        local_pin_blocks: int = 2,
    ) -> None:
        if not layer_indices:
            raise ValueError("layer_indices must be non-empty")
        self.layer_indices: Tuple[int, ...] = tuple(int(i) for i in layer_indices)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.block_size = int(block_size)
        self.slab_blocks = int(slab_blocks)
        self.k_eq_v = bool(k_eq_v)
        self.dtype = dtype
        self.device = torch.device(device)
        self.pin_host_memory = bool(pin_host_memory)
        self.static_pinned_blocks: Tuple[int, ...] = tuple(sorted({int(b) for b in pinned_blocks if int(b) >= 0}))
        self.local_pin_blocks = max(0, int(local_pin_blocks))

        self.slabs: Dict[int, ClockLRUSlab] = {}
        self._stores: Dict[int, _LayerColdStore] = {}
        self._telemetry: Dict[int, ColdKVTelemetry] = {}
        self._user_pinned: Dict[int, Set[int]] = {}
        self._auto_local_pinned: Dict[int, Set[int]] = {}

        for layer_idx in self.layer_indices:
            self.slabs[layer_idx] = ClockLRUSlab(
                slab_blocks=self.slab_blocks,
                num_kv_heads=self.num_kv_heads,
                block_size=self.block_size,
                head_dim=self.head_dim,
                dtype=self.dtype,
                device=self.device,
                k_eq_v=self.k_eq_v,
            )
            self._stores[layer_idx] = _LayerColdStore(
                num_kv_heads=self.num_kv_heads,
                block_size=self.block_size,
                head_dim=self.head_dim,
                dtype=self.dtype,
                k_eq_v=self.k_eq_v,
                pin_host_memory=self.pin_host_memory,
            )
            self._telemetry[layer_idx] = ColdKVTelemetry()
            self._user_pinned[layer_idx] = set(self.static_pinned_blocks)
            self._auto_local_pinned[layer_idx] = set()

        self._mmap_file: Optional[Any] = None
        self._mmap_obj: Optional[mmap.mmap] = None
        self.mmap_path: Optional[Path] = None
        self.last_fetch_stats: Dict[str, Any] = {}

    @property
    def is_mmap_backed(self) -> bool:
        return self._mmap_obj is not None

    def close(self) -> None:
        """Releases any open read-only mmap handle and file descriptor cleanly."""
        for store in self._stores.values():
            store.mmap_k = None
            store.mmap_v = None
        if self._mmap_obj is not None:
            try:
                self._mmap_obj.close()
            except Exception:
                pass
            self._mmap_obj = None
        if self._mmap_file is not None:
            try:
                self._mmap_file.close()
            except Exception:
                pass
            self._mmap_file = None

    def __enter__(self) -> "TieredColdKVCache":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _require_layer(self, layer_idx: int) -> Tuple[ClockLRUSlab, _LayerColdStore, ColdKVTelemetry]:
        lid = int(layer_idx)
        if lid not in self.slabs:
            raise KeyError(
                f"Layer {lid} is not managed by TieredColdKVCache (managed: {self.layer_indices})"
            )
        return self.slabs[lid], self._stores[lid], self._telemetry[lid]

    def _sync_layer_pins(self, layer_idx: int) -> None:
        slab, store, _ = self._require_layer(layer_idx)
        nb = store.num_blocks
        auto_pins: Set[int] = set()
        if self.local_pin_blocks > 0 and nb > 0:
            max_auto = max(0, self.slab_blocks - len(self._user_pinned[layer_idx]) - 1)
            eff_local = min(self.local_pin_blocks, max_auto, nb)
            if eff_local > 0:
                auto_pins = set(range(nb - eff_local, nb))
        self._auto_local_pinned[layer_idx] = auto_pins
        combined = {b for b in (self._user_pinned[layer_idx] | auto_pins) if 0 <= b < max(nb, 1)}
        slab.set_pinned_blocks(sorted(combined))

    def pin_blocks(self, layer_idx: int, block_ids: Sequence[int]) -> None:
        """Explicitly pins `block_ids` in `layer_idx`'s CLOCK slab so they cannot be evicted."""
        self._require_layer(layer_idx)
        for b in block_ids:
            if int(b) >= 0:
                self._user_pinned[int(layer_idx)].add(int(b))
        self._sync_layer_pins(int(layer_idx))

    def unpin_blocks(self, layer_idx: int, block_ids: Sequence[int]) -> None:
        """Unpins `block_ids` from explicit pinning in `layer_idx`'s CLOCK slab."""
        self._require_layer(layer_idx)
        for b in block_ids:
            self._user_pinned[int(layer_idx)].discard(int(b))
        self._sync_layer_pins(int(layer_idx))

    def get_pinned_blocks(self, layer_idx: int) -> Tuple[int, ...]:
        slab, _, _ = self._require_layer(layer_idx)
        return tuple(sorted(slab.pinned_block_ids))

    def seq_len(self, layer_idx: int) -> int:
        _, store, _ = self._require_layer(layer_idx)
        return store.seq_len

    def num_blocks(self, layer_idx: int) -> int:
        _, store, _ = self._require_layer(layer_idx)
        return store.num_blocks

    def _normalize_kv_input(
        self,
        k: torch.Tensor,
        v: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if k.dim() == 4:
            if k.shape[0] != 1:
                raise ValueError(f"TieredColdKVCache expects batch size B=1, got {tuple(k.shape)}")
            k_3d = k[0]
        elif k.dim() == 3:
            k_3d = k
        else:
            raise ValueError(f"Expected 3D (H_kv, S, D) or 4D (1, H_kv, S, D) k tensor, got {tuple(k.shape)}")

        k_cpu = k_3d.detach().to(device="cpu", dtype=self.dtype).contiguous()
        v_cpu: Optional[torch.Tensor] = None
        if not self.k_eq_v:
            if v is None:
                raise ValueError("v tensor must be provided when k_eq_v=False")
            if v.dim() == 4:
                if v.shape[0] != 1:
                    raise ValueError(f"TieredColdKVCache expects batch size B=1 for v, got {tuple(v.shape)}")
                v_3d = v[0]
            elif v.dim() == 3:
                v_3d = v
            else:
                raise ValueError(f"Expected 3D or 4D v tensor, got {tuple(v.shape)}")
            if v_3d.shape != k_3d.shape:
                raise ValueError(f"k shape {tuple(k_3d.shape)} != v shape {tuple(v_3d.shape)}")
            v_cpu = v_3d.detach().to(device="cpu", dtype=self.dtype).contiguous()
        return k_cpu, v_cpu

    def prefill_layer(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: Optional[torch.Tensor] = None,
        *,
        warm_slab: bool = True,
    ) -> int:
        """
        Prefills a Global layer's cold KV store (write-through to Tier-2 Host RAM)
        and optionally warms the Tier-1 CLOCK LRU slab with pinned sink + recent blocks.

        Returns:
            Number of blocks stored (`ceil(S / block_size)`).
        """
        slab, store, _ = self._require_layer(layer_idx)
        k_cpu, v_cpu = self._normalize_kv_input(k, v)
        nb = store.write_prefill(k_cpu, v_cpu)
        slab.reset()
        self._sync_layer_pins(layer_idx)

        if warm_slab and nb > 0:
            warm_ids: List[int] = []
            # Pin sink/user-pinned blocks first
            for b in sorted(slab.pinned_block_ids):
                if 0 <= b < nb and len(warm_ids) < self.slab_blocks:
                    warm_ids.append(b)
            # Fill remaining slab capacity with the most recent tail blocks
            rem = self.slab_blocks - len(warm_ids)
            if rem > 0:
                warm_set = set(warm_ids)
                tail_candidates = [b for b in range(max(0, nb - self.slab_blocks), nb) if b not in warm_set]
                warm_ids.extend(tail_candidates[-rem:])
            for run_start, run_len in coalesce_block_runs(warm_ids):
                k_run, v_run = store.read_contiguous_run(run_start, run_len)
                k_dev = k_run.to(device=self.device, non_blocking=(self.device.type == "cuda"))
                v_dev = (
                    None
                    if v_run is None
                    else v_run.to(device=self.device, non_blocking=(self.device.type == "cuda"))
                )
                for offset in range(run_len):
                    blk = run_start + offset
                    slot, _ = slab.allocate_slot(blk)
                    slab.write_slot(slot, k_dev[offset], None if v_dev is None else v_dev[offset])
        return nb

    def append_tokens(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: Optional[torch.Tensor] = None,
    ) -> int:
        """
        Appends newly decoded tokens to `layer_idx` with write-through coherency to
        both cold store (Host RAM / RAM tail overlay if mmap-backed, 0 SSD writes)
        and Tier-1 CLOCK slab if touched blocks are resident.

        Returns:
            Updated `seq_len` for `layer_idx`.
        """
        slab, store, _ = self._require_layer(layer_idx)
        k_cpu, v_cpu = self._normalize_kv_input(k_new, v_new)
        touched_blocks = store.append_tokens(k_cpu, v_cpu)
        self._sync_layer_pins(layer_idx)

        # Keep Tier-1 slab coherent for any resident or newly pinned touched block
        for blk in touched_blocks:
            slot = slab.lookup(blk, touch=True)
            if slot >= 0 or blk in slab.pinned_block_ids:
                k_blk, v_blk = store.read_contiguous_run(blk, 1)
                if slot < 0:
                    slot, _ = slab.allocate_slot(blk)
                slab.write_slot(
                    slot,
                    k_blk[0].to(device=self.device, non_blocking=(self.device.type == "cuda")),
                    None if v_blk is None else v_blk[0].to(device=self.device, non_blocking=(self.device.type == "cuda")),
                )
        return store.seq_len

    def save_cold_state(self, path: Union[str, Path]) -> Path:
        """
        Serializes all managed layers' cold KV tensors to a 64-byte aligned binary `.state`
        snapshot suitable for zero-copy read-only `mmap` loading via `from_mmap_state`.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        layer_arrays: Dict[int, Tuple[np.ndarray, Optional[np.ndarray]]] = {}
        seq_lens: Dict[str, int] = {}
        num_blocks_map: Dict[str, int] = {}

        for lid in self.layer_indices:
            store = self._stores[lid]
            nb = store.num_blocks
            seq_lens[str(lid)] = int(store.seq_len)
            num_blocks_map[str(lid)] = int(nb)
            if nb > 0:
                k_all, v_all = store.read_contiguous_run(0, nb)
                k_np = _torch_to_storage_numpy(k_all)
                v_np = None if self.k_eq_v or v_all is None else _torch_to_storage_numpy(v_all)
            else:
                np_dt = _DTYPE_TO_NP_STORAGE[self.dtype]
                k_np = np.empty((0, self.num_kv_heads, self.block_size, self.head_dim), dtype=np_dt)
                v_np = None if self.k_eq_v else np.empty_like(k_np)
            layer_arrays[lid] = (k_np, v_np)

        # Two-pass header sizing so aligned data offsets are exact
        offsets: Dict[str, Dict[str, Optional[int]]] = {
            str(lid): {"k": 0, "v": (None if self.k_eq_v else 0)} for lid in self.layer_indices
        }

        def _build_header(off_map: Dict[str, Dict[str, Optional[int]]]) -> bytes:
            meta = {
                "version": 1,
                "layer_indices": list(self.layer_indices),
                "num_kv_heads": self.num_kv_heads,
                "head_dim": self.head_dim,
                "block_size": self.block_size,
                "k_eq_v": self.k_eq_v,
                "dtype": _DTYPE_TO_NAME[self.dtype],
                "seq_lens": seq_lens,
                "num_blocks": num_blocks_map,
                "offsets": off_map,
            }
            return json.dumps(meta, sort_keys=True).encode("utf-8")

        # Iterate until header size stabilizes (converges in <= 2 iterations)
        data_start = 0
        for _ in range(4):
            hdr_bytes = _build_header(offsets)
            prefix_len = len(_STATE_MAGIC) + 8 + len(hdr_bytes)
            cand_start = _align_up(prefix_len, _STATE_ALIGNMENT)
            cur = cand_start
            new_offsets: Dict[str, Dict[str, Optional[int]]] = {}
            for lid in self.layer_indices:
                k_np, v_np = layer_arrays[lid]
                k_off = cur
                cur = _align_up(cur + k_np.nbytes, _STATE_ALIGNMENT)
                v_off: Optional[int] = None
                if not self.k_eq_v and v_np is not None:
                    v_off = cur
                    cur = _align_up(cur + v_np.nbytes, _STATE_ALIGNMENT)
                new_offsets[str(lid)] = {"k": k_off, "v": v_off}
            if new_offsets == offsets and cand_start == data_start:
                break
            offsets = new_offsets
            data_start = cand_start

        hdr_bytes = _build_header(offsets)
        prefix_len = len(_STATE_MAGIC) + 8 + len(hdr_bytes)
        assert prefix_len <= data_start

        with open(out_path, "wb") as f:
            f.write(_STATE_MAGIC)
            f.write(struct.pack("<Q", len(hdr_bytes)))
            f.write(hdr_bytes)
            pad0 = data_start - prefix_len
            if pad0 > 0:
                f.write(b"\x00" * pad0)
            for lid in self.layer_indices:
                k_np, v_np = layer_arrays[lid]
                k_off = int(offsets[str(lid)]["k"] or 0)
                if f.tell() < k_off:
                    f.write(b"\x00" * (k_off - f.tell()))
                f.write(k_np.tobytes(order="C"))
                if not self.k_eq_v and v_np is not None:
                    v_off = int(offsets[str(lid)]["v"] or 0)
                    if f.tell() < v_off:
                        f.write(b"\x00" * (v_off - f.tell()))
                    f.write(v_np.tobytes(order="C"))

        return out_path

    @classmethod
    def from_mmap_state(
        cls,
        path: Union[str, Path],
        *,
        slab_blocks: int = 64,
        device: Union[str, torch.device] = "cpu",
        pinned_blocks: Sequence[int] = (0,),
        local_pin_blocks: int = 2,
        pin_host_memory: bool = False,
        warm_slab: bool = False,
    ) -> "TieredColdKVCache":
        """
        Opens a `.state` snapshot in strict zero-copy read-only `mmap` mode (`mmap.ACCESS_READ`).
        Decoding against the returned cache produces strictly `0` bytes of disk writes.
        """
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Cold-KV state file not found: {in_path}")

        f = open(in_path, "rb")
        try:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            f.close()
            raise

        try:
            if len(mm) < len(_STATE_MAGIC) + 8 or mm[: len(_STATE_MAGIC)] != _STATE_MAGIC:
                raise ValueError(f"Invalid Cold-KV state header in {in_path}")
            hdr_len = struct.unpack("<Q", mm[len(_STATE_MAGIC) : len(_STATE_MAGIC) + 8])[0]
            hdr_start = len(_STATE_MAGIC) + 8
            hdr_end = hdr_start + hdr_len
            meta = json.loads(mm[hdr_start:hdr_end].decode("utf-8"))

            dtype_name = str(meta["dtype"])
            if dtype_name not in _NAME_TO_DTYPE:
                raise ValueError(f"Unsupported dtype in state header: {dtype_name}")
            dtype = _NAME_TO_DTYPE[dtype_name]
            np_dt = _DTYPE_TO_NP_STORAGE[dtype]

            cache = cls(
                layer_indices=meta["layer_indices"],
                num_kv_heads=int(meta["num_kv_heads"]),
                head_dim=int(meta["head_dim"]),
                block_size=int(meta["block_size"]),
                slab_blocks=int(slab_blocks),
                k_eq_v=bool(meta["k_eq_v"]),
                dtype=dtype,
                device=device,
                pin_host_memory=pin_host_memory,
                pinned_blocks=pinned_blocks,
                local_pin_blocks=local_pin_blocks,
            )
            cache._mmap_file = f
            cache._mmap_obj = mm
            cache.mmap_path = in_path

            H_kv = cache.num_kv_heads
            RB = cache.block_size
            D = cache.head_dim

            for lid in cache.layer_indices:
                key = str(lid)
                nb = int(meta["num_blocks"][key])
                seq_len = int(meta["seq_lens"][key])
                off_info = meta["offsets"][key]
                elem_count = nb * H_kv * RB * D

                k_off = int(off_info["k"])
                k_view = np.frombuffer(mm, dtype=np_dt, count=elem_count, offset=k_off).reshape(
                    (nb, H_kv, RB, D)
                )
                k_view.setflags(write=False)

                v_view: Optional[np.ndarray] = None
                if not cache.k_eq_v:
                    v_off = int(off_info["v"])
                    v_view = np.frombuffer(mm, dtype=np_dt, count=elem_count, offset=v_off).reshape(
                        (nb, H_kv, RB, D)
                    )
                    v_view.setflags(write=False)

                cache._stores[lid].set_mmap_prefix(seq_len=seq_len, mmap_k=k_view, mmap_v=v_view)
                cache._sync_layer_pins(lid)

                if warm_slab and nb > 0:
                    slab = cache.slabs[lid]
                    warm_ids = [b for b in sorted(slab.pinned_block_ids) if 0 <= b < nb][: cache.slab_blocks]
                    for r_s, r_l in coalesce_block_runs(warm_ids):
                        k_run, v_run = cache._stores[lid].read_contiguous_run(r_s, r_l)
                        k_dev = k_run.to(device=cache.device)
                        v_dev = None if v_run is None else v_run.to(device=cache.device)
                        for off in range(r_l):
                            slot, _ = slab.allocate_slot(r_s + off)
                            slab.write_slot(slot, k_dev[off], None if v_dev is None else v_dev[off])

            return cache
        except Exception:
            mm.close()
            f.close()
            raise

    def fetch_blocks(
        self,
        layer_idx: int,
        block_ids: Union[Sequence[int], torch.Tensor],
        *,
        trim_partial_tail: bool = True,
        return_stats: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]],
    ]:
        """
        Gathers KV blocks for `layer_idx` through the Tier-1 CLOCK LRU slab with
        coalesced contiguous-run transfers on miss (zero disk writes).

        Args:
            layer_idx: Managed Global layer index.
            block_ids: 1D sequence or tensor of block IDs in `[0, num_blocks)`.
            trim_partial_tail: If True, strips padding tokens from a partial final block.
            return_stats: If True, returns `(k_gathered, v_gathered, step_stats_dict)`.

        Returns:
            `k_gathered, v_gathered` of shape `(1, H_kv, S_gathered, head_dim)` on `self.device`
            (with `v_gathered is k_gathered` when `k_eq_v=True`), plus optional `step_stats`.
        """
        slab, store, layer_tel = self._require_layer(layer_idx)

        if isinstance(block_ids, torch.Tensor):
            req_list = [int(x) for x in block_ids.detach().reshape(-1).tolist()]
        else:
            req_list = [int(x) for x in block_ids]

        if len(req_list) == 0:
            empty = torch.empty((1, self.num_kv_heads, 0, self.head_dim), dtype=self.dtype, device=self.device)
            step_tel = ColdKVTelemetry(fetch_calls=1)
            layer_tel.merge_from(step_tel)
            stats_dict = step_tel.to_dict()
            stats_dict["runs"] = []
            self.last_fetch_stats = stats_dict
            return (empty, empty, stats_dict) if return_stats else (empty, empty)

        nb = store.num_blocks
        for b in req_list:
            if b < 0 or b >= nb:
                raise IndexError(f"Requested block_id {b} out of range [0, {nb}) for layer {layer_idx}")

        # 1. Deduplicate block IDs for slab lookup while preserving requested order for gather
        unique_order: List[int] = []
        seen: Set[int] = set()
        for b in req_list:
            if b not in seen:
                seen.add(b)
                unique_order.append(b)

        hit_slots: Dict[int, int] = {}
        missed_blocks: List[int] = []
        step_hits = 0
        step_misses = 0

        for b in unique_order:
            slot = slab.lookup(b, touch=True)
            if slot >= 0:
                hit_slots[b] = slot
                step_hits += 1
            else:
                missed_blocks.append(b)
                step_misses += 1

        # 2. Coalesce missed blocks into contiguous runs before transferring from Host RAM / RO mmap
        runs = coalesce_block_runs(missed_blocks)
        step_evictions = 0
        step_bytes = 0
        bytes_per_blk = slab.bytes_per_block

        # Protect already-resident hit slots for this request so they are not evicted mid-gather
        protected: Set[int] = set(hit_slots.values())
        evictable_capacity = self.slab_blocks - slab.num_pinned_slots
        # Count how many non-pinned hit slots are protected
        non_pinned_protected = sum(1 for s in protected if not slab.pinned_mask[s])
        # Determine if ALL missed blocks can coexist simultaneously in the slab
        fits_in_slab = (
            len(missed_blocks) <= (self.slab_blocks - slab.num_pinned_slots - non_pinned_protected)
            if evictable_capacity > 0
            else len(missed_blocks) == 0
        )

        # Streaming fallback buffer used ONLY if a single request asks for more unique blocks
        # than the entire unpinned slab capacity (still respects pinned_mask strictly!).
        overflow_k: Dict[int, torch.Tensor] = {}
        overflow_v: Dict[int, torch.Tensor] = {}

        for run_start, run_len in runs:
            k_run_cpu, v_run_cpu = store.read_contiguous_run(run_start, run_len)
            k_run_dev = k_run_cpu.to(device=self.device, non_blocking=(self.device.type == "cuda"))
            v_run_dev = (
                None
                if v_run_cpu is None
                else v_run_cpu.to(device=self.device, non_blocking=(self.device.type == "cuda"))
            )
            step_bytes += run_len * bytes_per_blk

            for off in range(run_len):
                blk = run_start + off
                if fits_in_slab:
                    slot, did_evict = slab.allocate_slot(blk, protected_slots=protected)
                    if did_evict:
                        step_evictions += 1
                    slab.write_slot(
                        slot,
                        k_run_dev[off],
                        None if v_run_dev is None else v_run_dev[off],
                    )
                    hit_slots[blk] = slot
                    protected.add(slot)
                else:
                    # If there are zero evictable slots at all (all slots pinned), raise cleanly
                    if slab.num_pinned_slots >= self.slab_blocks:
                        slab.allocate_slot(blk, protected_slots=protected)
                    # Otherwise stage in slab when room remains, or stream directly for overflow
                    can_place = (
                        slab._next_free_slot < self.slab_blocks
                        or (slab.num_pinned_slots + sum(1 for s in protected if not slab.pinned_mask[s]))
                        < self.slab_blocks
                    )
                    if can_place:
                        slot, did_evict = slab.allocate_slot(blk, protected_slots=protected)
                        if did_evict:
                            step_evictions += 1
                        slab.write_slot(
                            slot,
                            k_run_dev[off],
                            None if v_run_dev is None else v_run_dev[off],
                        )
                        hit_slots[blk] = slot
                        protected.add(slot)
                    else:
                        overflow_k[blk] = k_run_dev[off]
                        if v_run_dev is not None:
                            overflow_v[blk] = v_run_dev[off]

        # 3. Assemble gathered K (and V) in exact requested block order
        RB = self.block_size
        has_partial_tail = (
            trim_partial_tail
            and (store.seq_len % RB != 0)
            and ((nb - 1) in seen)
        )

        if not overflow_k:
            slot_indices = torch.tensor(
                [hit_slots[b] for b in req_list], dtype=torch.long, device=self.device
            )
            k_blks = slab.k_slab.index_select(0, slot_indices)  # (M, H_kv, RB, D)
            if self.k_eq_v:
                v_blks = None
            else:
                assert slab.v_slab is not None
                v_blks = slab.v_slab.index_select(0, slot_indices)
        else:
            k_list = [
                slab.k_slab[hit_slots[b]] if b in hit_slots else overflow_k[b]
                for b in req_list
            ]
            k_blks = torch.stack(k_list, dim=0)
            if self.k_eq_v:
                v_blks = None
            else:
                assert slab.v_slab is not None
                v_list = [
                    slab.v_slab[hit_slots[b]] if b in hit_slots else overflow_v[b]
                    for b in req_list
                ]
                v_blks = torch.stack(v_list, dim=0)

        M = len(req_list)
        if not has_partial_tail:
            k_gathered = (
                k_blks.permute(1, 0, 2, 3)
                .contiguous()
                .reshape(1, self.num_kv_heads, M * RB, self.head_dim)
            )
            if self.k_eq_v or v_blks is None:
                v_gathered = k_gathered
            else:
                v_gathered = (
                    v_blks.permute(1, 0, 2, 3)
                    .contiguous()
                    .reshape(1, self.num_kv_heads, M * RB, self.head_dim)
                )
        else:
            # Slice valid tokens per block so partial final block has zero padding tokens
            k_parts: List[torch.Tensor] = []
            v_parts: List[torch.Tensor] = []
            for idx_i, b in enumerate(req_list):
                vlen = store.valid_tokens_in_block(b)
                k_parts.append(k_blks[idx_i, :, :vlen, :])
                if v_blks is not None:
                    v_parts.append(v_blks[idx_i, :, :vlen, :])
            k_gathered = torch.cat(k_parts, dim=1).unsqueeze(0).contiguous()
            if self.k_eq_v or v_blks is None:
                v_gathered = k_gathered
            else:
                v_gathered = torch.cat(v_parts, dim=1).unsqueeze(0).contiguous()

        step_tel = ColdKVTelemetry(
            hits=step_hits,
            misses=step_misses,
            evictions=step_evictions,
            bytes_transferred=step_bytes,
            contiguous_runs=len(runs),
            missed_blocks_fetched=len(missed_blocks),
            ssd_bytes_written=0,
            fetch_calls=1,
        )
        layer_tel.merge_from(step_tel)
        stats_dict = step_tel.to_dict()
        stats_dict["runs"] = runs
        self.last_fetch_stats = stats_dict

        if return_stats:
            return k_gathered, v_gathered, stats_dict
        return k_gathered, v_gathered

    def get_telemetry(self, layer_idx: Optional[int] = None) -> ColdKVTelemetry:
        """Returns exact cumulative telemetry for one layer or aggregated across all layers."""
        if layer_idx is not None:
            _, _, tel = self._require_layer(layer_idx)
            return ColdKVTelemetry(**asdict(tel))
        agg = ColdKVTelemetry()
        for tel in self._telemetry.values():
            agg.merge_from(tel)
        return agg

    def reset_telemetry(self, layer_idx: Optional[int] = None) -> None:
        if layer_idx is not None:
            self._require_layer(layer_idx)
            self._telemetry[int(layer_idx)] = ColdKVTelemetry()
        else:
            for lid in self.layer_indices:
                self._telemetry[lid] = ColdKVTelemetry()


def attend_tiered_cold_kv_decode(
    q: torch.Tensor,
    cold_kv: TieredColdKVCache,
    layer_idx: int,
    selected_block_ids: Union[Sequence[int], torch.Tensor],
    scale: float = 1.0,
    *,
    v_transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    return_stats: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
    """
    Exact sparse decode attention over `TieredColdKVCache` for Gemma 4 GQA geometry
    (e.g., `H_q = 32, H_kv = 4, head_dim = 512, scale = 1.0`).

    Supports both:
      - Shared 1D `selected_block_ids` `(K,)` across all heads, and
      - Per-head `selected_block_ids` of shape `(H_kv, K)`, `(1, H_kv, K)`, or `(1, H_q, K)`
        (performing a single coalesced union fetch followed by exact per-head masked softmax).

    Computes dot-product softmax in FP32 and casts output back to `q.dtype`, achieving
    exact parity (`max_abs_err < 1e-6` in fp32 / exact bf16) vs full-HBM KV.
    """
    squeeze_batch = False
    if q.dim() == 3:
        q_4d = q.unsqueeze(0)
        squeeze_batch = True
    elif q.dim() == 4:
        if q.shape[0] != 1:
            raise ValueError(f"attend_tiered_cold_kv_decode expects B=1, got q shape {tuple(q.shape)}")
        q_4d = q
    else:
        raise ValueError(f"Expected 3D or 4D query tensor, got shape {tuple(q.shape)}")

    B, H_q, S_q, D = q_4d.shape
    H_kv = cold_kv.num_kv_heads
    if D != cold_kv.head_dim:
        raise ValueError(f"Query head_dim {D} != cold_kv.head_dim {cold_kv.head_dim}")
    if H_q % H_kv != 0:
        raise ValueError(f"Query heads H_q={H_q} must be divisible by H_kv={H_kv}")
    G = H_q // H_kv

    # Detect 1D shared block list vs per-head block lists
    is_per_head = False
    if isinstance(selected_block_ids, torch.Tensor) and selected_block_ids.dim() >= 2:
        sel_t = selected_block_ids.detach()
        if sel_t.dim() == 3:
            if sel_t.shape[0] != 1:
                raise ValueError(f"Expected batch size 1 for selected_block_ids, got {tuple(sel_t.shape)}")
            sel_t = sel_t[0]
        if sel_t.shape[0] == 1:
            shared_ids = sorted({int(x) for x in sel_t[0].tolist()})
        else:
            is_per_head = True
            per_head_lists = [sorted({int(x) for x in sel_t[h].tolist()}) for h in range(sel_t.shape[0])]
            shared_ids = sorted({b for row in per_head_lists for b in row})
    else:
        if isinstance(selected_block_ids, torch.Tensor):
            raw_ids = [int(x) for x in selected_block_ids.detach().reshape(-1).tolist()]
        else:
            raw_ids = [int(x) for x in selected_block_ids]
        shared_ids = sorted(set(raw_ids))

    k_g, v_g, stats = cold_kv.fetch_blocks(
        layer_idx, shared_ids, trim_partial_tail=True, return_stats=True
    )
    if v_transform is not None:
        v_g = v_transform(v_g)

    S_sel = k_g.shape[2]
    if S_sel == 0:
        out_empty = torch.zeros_like(q_4d)
        out_res = out_empty[0] if squeeze_batch else out_empty
        return (out_res, stats) if return_stats else out_res

    q_dev = q_4d.to(device=k_g.device)
    if not is_per_head:
        # Zero-copy GQA batched matmul: (1, H_kv, G * S_q, D) @ (1, H_kv, D, S_sel)
        q_g = q_dev.float().reshape(1, H_kv, G * S_q, D)
        scores = torch.matmul(q_g, k_g.float().transpose(-2, -1)) * float(scale)
        weights = F.softmax(scores, dim=-1)
        out = torch.matmul(weights, v_g.float()).reshape(1, H_q, S_q, D).to(q_4d.dtype)
    else:
        num_sel_heads = len(per_head_lists)
        if num_sel_heads not in (H_kv, H_q):
            raise ValueError(
                f"Per-head selected_block_ids first dim {num_sel_heads} must equal H_kv={H_kv} or H_q={H_q}"
            )
        # Map each fetched block in `shared_ids` to its exact token slice in `k_g`
        store = cold_kv._stores[int(layer_idx)]
        blk_span: Dict[int, Tuple[int, int]] = {}
        cursor = 0
        for b in shared_ids:
            vlen = store.valid_tokens_in_block(b)
            blk_span[b] = (cursor, cursor + vlen)
            cursor += vlen

        head_mask = torch.zeros((1, num_sel_heads, 1, S_sel), dtype=torch.bool, device=k_g.device)
        for h_i, row_blks in enumerate(per_head_lists):
            for b in row_blks:
                s0, s1 = blk_span[b]
                head_mask[0, h_i, 0, s0:s1] = True

        if num_sel_heads == H_kv:
            q_g = q_dev.float().reshape(1, H_kv, G * S_q, D)
            scores = torch.matmul(q_g, k_g.float().transpose(-2, -1)) * float(scale)
            scores = scores.masked_fill(~head_mask, float("-inf"))
            weights = F.softmax(scores, dim=-1).nan_to_num(0.0)
            out = torch.matmul(weights, v_g.float()).reshape(1, H_q, S_q, D).to(q_4d.dtype)
        else:
            k_rep = k_g.float().unsqueeze(2).expand(1, H_kv, G, S_sel, D).reshape(1, H_q, S_sel, D)
            v_rep = v_g.float().unsqueeze(2).expand(1, H_kv, G, S_sel, D).reshape(1, H_q, S_sel, D)
            scores = torch.matmul(q_dev.float(), k_rep.transpose(-2, -1)) * float(scale)
            scores = scores.masked_fill(~head_mask, float("-inf"))
            weights = F.softmax(scores, dim=-1).nan_to_num(0.0)
            out = torch.matmul(weights, v_rep).to(q_4d.dtype)

    out = out.to(device=q.device)
    out_res = out[0] if squeeze_batch else out
    if return_stats:
        return out_res, stats
    return out_res


__all__ = [
    "GLOBAL_LAYER_INDICES",
    "DEFAULT_BLOCK_SIZE",
    "DEFAULT_NUM_KV_HEADS",
    "DEFAULT_HEAD_DIM",
    "ColdKVTelemetry",
    "ClockLRUSlab",
    "TieredColdKVCache",
    "coalesce_block_runs",
    "attend_tiered_cold_kv_decode",
]
