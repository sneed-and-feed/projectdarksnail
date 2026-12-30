# Project DarkSnail Documentation Index

Canonical entry point for technical specifications, benchmark ledgers, external baseline protocols, and historical release reports in `projectdarksnail`.

## Core References

| Document | Scope |
| :--- | :--- |
| [`../README.md`](../README.md) | Project overview, current `v0.8.1` headline results, active checkpoints, 15-repo spoke table, and directory layout. |
| [`../DARKSNAIL_ATLAS.md`](../DARKSNAIL_ATLAS.md) | Unified theorem-to-silicon verification matrix across all 15 repositories (Lean 4, `#![no_std]` arenas, BCM2712 cache simulation, static allocator audits). |
| [`EXPERIMENT_RESULTS.md`](EXPERIMENT_RESULTS.md) | Complete empirical ledger: ARC-AGI-1, LongBench QASPER & Banal NIAH, Cold-KV / `5-bit` LM Head / `32K` Fable, weight-space surgery, and ARC-AGI-3 progression (`v0.2.0` through `v0.8.1`), plus active vs. archived checkpoint index. |
| [`PINNED_EXTERNAL_BASELINES.md`](PINNED_EXTERNAL_BASELINES.md) | 4-tier external oracle, sparse-attention, and ARC baseline pinning protocol, receipt schema, and statistical standards. |

## Active Architecture Specifications

| Document | Scope |
| :--- | :--- |
| [`DARKSNAIL_V08_BEST_OF_K_CLICK.md`](DARKSNAIL_V08_BEST_OF_K_CLICK.md) | Current ARC-AGI-3 architecture: 7-submodule `arc3` split, greedy-anchored `pass@4` decoding, clock-synced playfield click laws, canonical 8-family `@goal_*` curriculum, Lean Thm 17, and `v0.8.1` verified 4-arm results (`72 / 183`, `22.7601%` RHAE, `0` regressions). |
| [`VERIFIED_BLOCK_SPARSE_KERNEL.md`](VERIFIED_BLOCK_SPARSE_KERNEL.md) | `BlockBridge.lean` (`59` theorems), `#![no_std]` Rust SIMD `SparseRouteArena` (`796,096 B`), Triton `HiLS` prefill, and `JSSA`/`CVSA`/`CertKV` decode kernels. |
| [`WEIGHT_SPACE_SURGERY_AND_STIEFEL_LORA.md`](WEIGHT_SPACE_SURGERY_AND_STIEFEL_LORA.md) | `5-bit (4+1)` bit-plane `Q8_0` LM head (`1.286 ms`, `1.484x` vs. cuBLAS `bf16`), reversible `p-RoPE` / MLP circuit edits (`0.0` revert error), and `Stiefel-LoRA` (Loop A & Loop B). |
| [`DARKSNAIL_GEMMA4_31B_ARCHITECTURE.md`](DARKSNAIL_GEMMA4_31B_ARCHITECTURE.md) | Foundational `google/gemma-4-31B-it` mapping (`5:1` Local/Global, `p-RoPE`, `k_eq_v`), callosal extraction, and initial ARC-AGI-3 world-model architecture. |
| [`../scripts/gcp_gpu_runner/README.md`](../scripts/gcp_gpu_runner/README.md) | Headless Cloud Run `1x NVIDIA RTX PRO 6000 (96 GiB)` & Spot GCE execution guide with zero-`tmpfs` GCS FUSE streaming. |

## Research Preprints

| Document | Scope |
| :--- | :--- |
| [`../papers/darksnail_v2_preprint.md`](../papers/darksnail_v2_preprint.md) | Core bidirectional synthesis of ultrametric dyadic hydrodynamics and lateralized neuromorphic reasoning (ARC-AGI-1 & Llama 3.1 8B). |
| [`../papers/darksnail_gemma4_arc3_preprint.md`](../papers/darksnail_gemma4_arc3_preprint.md) | Scaling sparse synthesis to `google/gemma-4-31B-it` and embodied interactive reasoning on ARC-AGI-3. |

## Historical Release Reports (Archived Milestones)

These standalone reports document the incremental path from `v0.4.0` through `v0.7.0` and correspond to archived adapters/receipts retained for reproducibility.

| Document | Milestone Summary |
| :--- | :--- |
| [`DARKSNAIL_V07_FALSIFICATION_CLICK.md`](DARKSNAIL_V07_FALSIFICATION_CLICK.md) | Empirical mirage falsification, component click laws, 8-predicate Goal-DSL, Lean Thm 16 (`72 / 183`, `22.7602%` RHAE). |
| [`DARKSNAIL_V06_MACRO_CAUSAL.md`](DARKSNAIL_V06_MACRO_CAUSAL.md) | `OptionLevelBeamPlanner`, `CausalSubgoalStack`, `S_16` role abstraction, Lean Thm 15, and zero-regression stabilization (`71 / 183`, `22.7604%` RHAE). |
| [`DARKSNAIL_V05_STALL_GOAL_SOLVER.md`](DARKSNAIL_V05_STALL_GOAL_SOLVER.md) | Stall-activated relational goal distiller, 6-schema executable `@goal_*` VLM DSL, and first live Gemma 4 ARC-AGI-3 solve (`71 / 183`, `22.7494%` RHAE). |
| [`DARKSNAIL_V04_JEPA_CROSS_POLLINATION.md`](DARKSNAIL_V04_JEPA_CROSS_POLLINATION.md) | Wide `SphericalForkJEPASidecar`, `VLJEPACallosalGate` (`1.0000` AUROC, `-36.0%` VLM calls), `Drift-JEPA`, and Lean Thm 14 (`69 / 183`, `22.7440%` RHAE). |
