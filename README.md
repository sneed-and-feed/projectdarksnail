# Project DarkSnail

Bi-hemispheric reasoning, ultrametric `p-RoPE` sparse attention, and formally verified world modeling across frozen `google/gemma-4-31B-it` and `Meta-Llama-3.1-8B-Instruct` backbones.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23497692.svg)](https://doi.org/10.5281/zenodo.23497692)
[![CI](https://github.com/sneed-and-feed/projectdarksnail/actions/workflows/ci.yml/badge.svg)](https://github.com/sneed-and-feed/projectdarksnail/actions/workflows/ci.yml)
[![Lean 4](https://img.shields.io/badge/Lean_4_v4.36.0-193_Theorems_(0_Sorry)-brightgreen)](#2-formal-verification)
[![Tests](https://img.shields.io/badge/pytest-484_collected-brightgreen)](#7-quickstart-tests--citation)
[![ARC-AGI-1](https://img.shields.io/badge/ARC--AGI--1-38%2F400_(9.50%25)-blue)](#31-arc-agi-1-evaluation-n--400)
[![ARC-AGI-3](https://img.shields.io/badge/ARC--AGI--3-72%2F183%20(39.34%25)%20%7C%205%20Wins-purple)](#32-arc-agi-3-interactive-evaluation-25-games-183-levels)
[![License: CC0-1.0](https://img.shields.io/badge/License-CC0_1.0-lightgrey.svg)](LICENSE)

Project DarkSnail (`v0.8.1`) unifies the ultrametric block-sparse attention topology of [`sparse-ai`](https://github.com/sneed-and-feed/sparse-ai) with the transcallosal System 1 / System 2 architecture of [`brain-ai`](https://github.com/sneed-and-feed/brain-ai). It provides:

- **Sparse long-context inference** on frozen `google/gemma-4-31B-it` (60 layers, 5:1 Local/Global interleave, `d = 5376`, `global_head_dim = 512`, `H_kv_global = 4`, `attention_k_eq_v = True`, 25% `p-RoPE` on global layers `[5, 11, 17, 23, 29, 35, 41, 47, 53, 59]`, `arXiv:2607.02770`) and `Meta-Llama-3.1-8B-Instruct` (32 layers, `d = 4096`).
- **Systems acceleration** via a `#![no_std]` Rust SIMD routing arena, physical Triton block-sparse prefill/decode kernels, tiered read-only Cold-KV caching (`64K–256K`), exact `5-bit (4+1)` bit-plane `Q8_0` LM-head pruning, reversible `p-RoPE` circuit edits, and Riemannian `Stiefel-LoRA` adapters.
- **Embodied interactive reasoning** on ARC-AGI-3 (`25` public games, `183` levels) combining algebraic world modeling, spherical JEPA dynamics, macro-option planning, empirical mirage falsification, playfield-scoped click laws, and greedy-anchored best-of-K executable `@goal_*` distillation under frozen Gemma 4 31B — with zero game-ID branching and zero environment-source inspection.

## Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Formal Verification](#2-formal-verification)
3. [Benchmarks](#3-benchmarks)
4. [Active Checkpoints](#4-active-checkpoints)
5. [Hub-and-Spoke Ecosystem](#5-hub-and-spoke-ecosystem)
6. [Repository Structure](#6-repository-structure)
7. [Quickstart, Tests & Citation](#7-quickstart-tests--citation)

### Key Documents

- **Preprints:** [`papers/darksnail_v2_preprint.md`](papers/darksnail_v2_preprint.md) (core bidirectional synthesis) · [`papers/darksnail_gemma4_arc3_preprint.md`](papers/darksnail_gemma4_arc3_preprint.md) (Gemma 4 31B & ARC-AGI-3)
- **Documentation Index:** [`docs/README.md`](docs/README.md) · [`docs/EXPERIMENT_RESULTS.md`](docs/EXPERIMENT_RESULTS.md) (complete benchmark & historical ledger) · [`DARKSNAIL_ATLAS.md`](DARKSNAIL_ATLAS.md) (cross-ecosystem verification matrix)
- **Current Specs:** [`docs/DARKSNAIL_V08_BEST_OF_K_CLICK.md`](docs/DARKSNAIL_V08_BEST_OF_K_CLICK.md) (modular `arc3`, best-of-K `@goal_*`, playfield click laws) · [`docs/VERIFIED_BLOCK_SPARSE_KERNEL.md`](docs/VERIFIED_BLOCK_SPARSE_KERNEL.md) · [`docs/WEIGHT_SPACE_SURGERY_AND_STIEFEL_LORA.md`](docs/WEIGHT_SPACE_SURGERY_AND_STIEFEL_LORA.md) · [`docs/PINNED_EXTERNAL_BASELINES.md`](docs/PINNED_EXTERNAL_BASELINES.md)
- **GPU Execution:** [`notebooks/darksnail_v08_best_of_k_click_colab.ipynb`](notebooks/darksnail_v08_best_of_k_click_colab.ipynb) · [`notebooks/darksnail_longctx_hyperopt_colab.ipynb`](notebooks/darksnail_longctx_hyperopt_colab.ipynb) · [`scripts/gcp_gpu_runner/README.md`](scripts/gcp_gpu_runner/README.md)

---

## 1. Architecture Overview

| Subsystem | Core Primitives | Primary Modules | Verified Outcome |
| :--- | :--- | :--- | :--- |
| **Callosal Extraction & Shape Prediction** | Beltrami exterior-curl outlier shielding, adelic medoids, Layer-29 `5376 -> 4096` row-orthonormal bridge, and enclosure shape rules. | [`darksnail/shell.py`](darksnail/shell.py), [`darksnail/gemma4.py`](darksnail/gemma4.py) | `1.0000` rule-spike cosine preservation; `419 / 419` (`100.0%`) eval and `393 / 416` (`94.47%`) train ARC-AGI-1 shape accuracy. |
| **Triad Readout & Spectral Field** | Skew-symmetric bilinear triad operator (`so(12)`), 201-channel 2D DCT/ray/Jordan basis, `so(8)` spherical cascade, and `blake2b` basis caching. | [`darksnail/readout.py`](darksnail/readout.py), [`darksnail/antenna.py`](darksnail/antenna.py) | Activates `8,192 / 8,192` latent `delta_z` coordinates; `0.000e+00` radial drift; `38.00 / 400` (`9.50%`) ARC-AGI-1 eval. |
| **Sparse Attention & Native Routing** | 75% `k_nope` `p-RoPE` subspace routing, KV-grouped binary `D-LSA`, `Stiefel-AdamW` + `SAS` calibration, 16-pt IG blind-head max-scoring, `HiLS` Triton prefill, and `JSSA`/`CVSA`/`CertKV` decode. | [`darksnail/gemma4.py`](darksnail/gemma4.py), [`ultrametric/block_sparse_kernel.py`](ultrametric/block_sparse_kernel.py), [`rust/darksnail_sparse_rs/`](rust/darksnail_sparse_rs/) | `100.0%` (`50/50`) Banal NIAH across `r = 2..5`; `49.40` legacy-6K and `47.23` modern-10K QASPER F1 (`r = 5`); `796,096 B` zero-alloc Rust arena. |
| **Tiered Cold-KV & Exact LM Head** | `VRAM -> Pinned RAM -> Read-Only mmap` Cold-KV cache, `EXPAND=12` + 3-pt Morse-MAD DMA coalescing, and `5-bit (4+1)` exact Cauchy-Schwarz bit-plane pruning. | [`darksnail/cold_kv.py`](darksnail/cold_kv.py), [`darksnail/window_expand.py`](darksnail/window_expand.py), [`darksnail/bitplane_lmhead.py`](darksnail/bitplane_lmhead.py), [`darksnail/weight_space.py`](darksnail/weight_space.py) | `4.50x` less PCIe traffic and `1.75x` faster decode at `256K` (`0 B` SSD writes); `1.286 ms` LM head (`1.484x` vs. cuBLAS `bf16`); `32K` Fable two-hop `CLEAN_PASS`. |
| **Weight Surgery & `Stiefel-LoRA`** | Contrastive `q_nope`/MLP reversible edits (`k_eq_v`-safe) and row-Stiefel LoRA with shared-prefix-masked APEX + RLVR. | [`darksnail/neuron_surgery.py`](darksnail/neuron_surgery.py), [`darksnail/auto_finetune.py`](darksnail/auto_finetune.py), [`darksnail/synthetic_pomdp_curriculum.py`](darksnail/synthetic_pomdp_curriculum.py) | `0.0` exact revert error (`24.66 KiB` patch); 8-family canonical Goal-DSL LoRA reaches `93.75%` held-out clean pass (`val_loss = 0.08945`). |
| **Modular Embodied Agent (ARC-AGI-3)** | 7 acyclic submodules behind a flat `arc3.py` facade: clock-content splitting, `ContactGraphSheaf`, `TropicalStateLatchSheaf`, `GF(q)` solvers, and elastic-anvil Minkowski BFS. | [`darksnail/arc3.py`](darksnail/arc3.py), `darksnail/arc3_*.py` | Clean decomposition with bit-exact parity; `5 / 25` full games won with `0` resets on all 5 wins (`sb26`, `cn04`, `tr87`, `sk48`, `re86`). |
| **Selective JEPA & Goal-DSL System-2** | `SphericalForkJEPASidecar` (`so(16)` Cayley + `SIGReg`), `VLJEPACallosalGate`, `MacroOptionCompiler`, `CausalSubgoalStack`, and `S_16` palette-role abstraction. | [`darksnail/jepa_sidecar.py`](darksnail/jepa_sidecar.py), [`darksnail/goal_distiller_v5.py`](darksnail/goal_distiller_v5.py), [`darksnail/macro_options_v6.py`](darksnail/macro_options_v6.py), [`darksnail/arc3_system2.py`](darksnail/arc3_system2.py) | `1.0000` `VL-JEPA` AUROC (`0.0000` FA); `1.192e-7` radial drift across `19K+` live forks; `0`-call cross-level carried goal revalidation. |
| **Mirage Falsification, Click Laws & Best-of-K** | Latch-scoped mirage falsification, clock-synced playfield-scoped click-law induction (`100%` pixel retrodiction), and greedy-anchored `pass@4` (`top_k=12, T=1.10`) with rank-capped heuristic fusion. | [`darksnail/click_laws_v7.py`](darksnail/click_laws_v7.py), [`darksnail/arc3_system2.py`](darksnail/arc3_system2.py), [`darksnail/arc3_agent.py`](darksnail/arc3_agent.py) | **`72 / 183` levels (`39.34%`, `22.7601%` RHAE, `0` regressions)**, `13` cumulative / `5` end-active `@goal_*`, `17,543` playfield click predictions. |

---

## 2. Formal Verification

Core mathematical, routing, memory, weight-space, and planning invariants are machine-checked in **Lean 4 (`v4.36.0`)** with **zero `sorry`**, **zero `admit`**, and **zero compiler warnings** across **`3,929` LOC** and **`193` public `theorem` declarations** (`195` total including `2` private helper theorems, plus `25` lemmas):

| Formalization File | LOC | Public Theorems (+ Lemmas) | Verified Invariants |
| :--- | :---: | :---: | :--- |
| [`formalization/OcclusionTriad.lean`](formalization/OcclusionTriad.lean) | `2,113` | `54` (`+25`) | Skew-symmetric triad antisymmetry and tie-breaking, tangent orthogonality, Step-0 homotopy, 2D RoPE medoid invariance, `SO(6)` stiffness rotors, 3-pt Morse+MAD shielding, MHD/Euler bijection, Kuramoto-Sakaguchi `K = V` shifts, Petri P/T-invariants, `FPRM` Banach halting, `Drift-JEPA` & Fork-JEPA confound cancellation (Thm 14), `S_16` role equivariance & TTL-gated subgoal termination (Thm 15), finite mirage elimination (Thm 16), and greedy-anchored best-of-K sound dominance & playfield click-law invariance (Thm 17). |
| [`formalization/BlockBridge.lean`](formalization/BlockBridge.lean) | `864` | `59` | Measure-preserving donor-recipient block bridge (`ΔBudget <= 0`), penultimate-slot retargeting invariance, bridge-aware residual zero overlap, causal-triangle window monotonicity, `CVSA` coverage contraction, `CertKV` tail-mean Cauchy-Schwarz bound, `1 / R_B` block mean-pool needle attenuation, and `LARK` write-set disjointness. |
| [`formalization/ColdKVBitPlane.lean`](formalization/ColdKVBitPlane.lean) | `558` | `45` | Bit-plane `Q8_0` upper-bound soundness, Gemma 4 `softcap * tanh(z / softcap)` strict monotonicity and argmax parity, `EXPAND=12` contiguous DMA coalescing bounds, and read-only `mmap` Cold-KV zero-write exact gather parity. |
| [`formalization/WeightSpaceSurgery.lean`](formalization/WeightSpaceSurgery.lean) | `394` | `35` | Block-Hadamard and sign-flip inner-product invariance, `5-bit (4+1)` lossless split and residual halving, `p-RoPE` `q_nope` isolation, `k_eq_v` mutation guard, bit-exact apply/revert surgery, and `Stiefel-LoRA` Step-0 homotopy. |

---

## 3. Benchmarks

Full per-task breakdowns, statistical tests, and historical iterations are archived in [`docs/EXPERIMENT_RESULTS.md`](docs/EXPERIMENT_RESULTS.md).

### 3.1 ARC-AGI-1 Evaluation (`N = 400`)

Evaluated with [`scripts/evaluate_darksnail_arc.py`](scripts/evaluate_darksnail_arc.py) ([`results/darksnail_arc_evaluation_summary.json`](results/darksnail_arc_evaluation_summary.json)) with zero task-ID branching. Out-of-sample shape-rule check on the ARC training split scores **`393 / 416` (`94.47%`)** ([`results/shape_and_pullback_generalization.json`](results/shape_and_pullback_generalization.json)).

| System Variant | Exact Shapes (`/ 419`) | Fractional Score (`/ 400`) | Accuracy (%) | Wilson 95% CI | Strict All-Pair Solved | Paired Exact McNemar `p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| System 1 Zero-Shot (`submission_s1_zero_shot.json`) | `368 / 419` (`87.83%`) | `0.50` | `0.125%` | `[0.01%, 1.19%]` | `0` | Baseline |
| `brain-ai` System 2 (`submission_s2_adapted.json`) | `368 / 419` (`87.83%`) | `16.50` | `4.125%` | `[2.57%, 6.55%]` | `15` | `3.05e-5` (vs. S1, `+15 / -0`) |
| **Project DarkSnail (`submission_darksnail_v2.json`)** | **`419 / 419` (`100.00%`)** | **`38.00`** | **`9.500%`** | **`[7.00%, 12.77%]`** | **`38`** | **`2.38e-7` (vs. S2, `+23 / -0`)** |

![Project DarkSnail ARC-AGI-1 Showcase Gallery](results/darksnail_v2_showcase_gallery.png)

![Project DarkSnail 201-Channel Continuous Spectral, Multi-Bounce Ray & Jordan Enclosure Basis](results/darksnail_spectral_field_basis.png)

### 3.2 ARC-AGI-3 Interactive Evaluation (`25` Games, `183` Levels)

Evaluated via [`scripts/evaluate_darksnail_arc3.py`](scripts/evaluate_darksnail_arc3.py) on all 25 public offline ARC-AGI-3 environments (`64 x 64` 16-color grids, `ARC3_SEED = 0`, `max_actions = 1000`, zero game-ID branching, zero environment-source reads) on `1x NVIDIA RTX PRO 6000 (96 GiB)` with frozen `google/gemma-4-31B-it` (`bfloat16`). Receipts: [`results/v081_best_of_k_click_rtx6000_20261230/`](results/v081_best_of_k_click_rtx6000_20261230/).

#### Current `v0.8.1` 4-Arm Paired Ablation

| Arm (`ARC3_SEED = 0`, `1000` actions/game) | Levels Solved | Full Wins | Official RHAE | VLM Calls | Cumul. / Active `@goal_*` | Playfield Click Preds | Wall Time (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| CPU Control (prior baseline + Wide-JEPA) | `71 / 183` (`38.80%`) | `5 / 25` | `22.7587%` | `0` | `0 / 0` | `5,768` | `1,090.4` |
| CPU + Clock-Synced Playfield Click Laws | `71 / 183` (`38.80%`) | `5 / 25` | `22.7587%` | `0` | `0 / 0` | `17,541` | `1,109.3` |
| Zero-Shot Gemma 4 31B + `pass@4` | `72 / 183` (`39.34%`) | `5 / 25` | `22.7598%` | `162` | `12 / 3` | `17,543` | `1,566.9` |
| **Full + Canonical 8-Family Goal-LoRA + `pass@4`** | **`72 / 183` (`39.34%`)** | **`5 / 25`** | **`22.7601%`** | **`157`** | **`13 / 5`** | **`17,543`** | **`1,533.1`** |

- **Zero regressions across all 25 games:** All 5 canonical full wins remain bit-exact (`sb26` `8/8` in `124` actions, `cn04` `6/6` in `186`, `tr87` `6/6` in `216`, `sk48` `8/8` in `498`, `re86` `8/8` in `611`, all with `0` resets), alongside `ka59` (`5/7`), `wa30` (`5/9`), `tu93` (`4/9`), `sc25` (`3/6`), `cd82` (`2/6`), `lf52` (`2/10`, LoRA unlock), `vc33` (`2/7`), and `ar25` (`2/8`, zero-shot unlock; disjoint union across both VLM arms reaches **`73 / 183`**, `39.89%`).
- **Peak goal induction & safe sampling:** The canonical 8-family LoRA arm verified **`13` cumulative / `5` end-active** `@goal_*` rules (`81` unique backup candidates, `0` fallbacks and `0` errors across all `137` batched multimodal backup calls).

#### Key Milestone Progression

| Configuration | Levels Solved (`/ 183`) | Games >= 1 Level | Full Wins (`/ 25`) | Official RHAE | Key Advance |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Unshielded Greedy | `1 / 183` (`0.55%`) | `1 / 25` | `0 / 25` | `0.0002%` | No clock-content split |
| Random Legal | `2 / 183` (`1.09%`) | `2 / 25` | `0 / 25` | `0.0013%` | Uniform baseline |
| `v0.2.0` Symbolic/Callosal | `63 / 183` (`34.43%`) | `25 / 25` | `4 / 25` | `19.9237%` | Clock-content split + Contact/Tropical sheaves |
| `v0.3.0` Multimodal Gemma 4 | `69 / 183` (`37.70%`) | `25 / 25` | `5 / 25` | `22.7440%` | `+re86` win, `ka59` `5/7`, `0` regressions |
| `v0.4.0` + Selective JEPA | `69 / 183` (`37.70%`) | `25 / 25` | `5 / 25` | `22.7440%` | `-36.0%` VLM calls (`225 -> 144`), `1.0000` AUROC |
| `v0.5.0` + Stall Goal Solver | `71 / 183` (`38.80%`) | `25 / 25` | `5 / 25` | `22.7494%` | `sc25` L3 (CPU) + first live VLM solve (`ar25` L2) |
| `v0.7.0` + Falsification & Click | `72 / 183` (`39.34%`) | `25 / 25` | `5 / 25` | `22.7602%` | Mirage falsification, 8-schema DSL, `lf52`/`ar25` |
| **`v0.8.1` + Modular `arc3` & `pass@4`** | **`72 / 183` (`39.34%`)** | **`25 / 25`** | **`5 / 25`** | **`22.7601%`** | **`13/5` verified `@goal_*`, `17,543` click preds, `0` regressions** |

![DarkSnail v0.8.1 Best-of-K and Click-Law Diagnostics](results/v081_best_of_k_click_rtx6000_20261230/v08_best_of_k_click_diagnostics.png)

### 3.3 Long-Context Sparse Attention, Cold-KV & Weight-Space Inference

All Gemma 4 31B experiments run in native `bfloat16` on `google/gemma-4-31B-it` with zero backbone quantization. Detailed receipts and cross-depth tables appear in [`docs/EXPERIMENT_RESULTS.md`](docs/EXPERIMENT_RESULTS.md) and [`docs/WEIGHT_SPACE_SURGERY_AND_STIEFEL_LORA.md`](docs/WEIGHT_SPACE_SURGERY_AND_STIEFEL_LORA.md).

#### Physical `block_sparse` Retrieval (`gemma4_31b_router_v5_dec2026.safetensors`, `30.53 MB`)

| Benchmark (`google/gemma-4-31B-it` `bfloat16`) | Dense (`r = 0`) | `window@5` | `v4_triad@5` | **`darksnail@5`** | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Banal NIAH (`50` positions, `N = 4,096`) | `100.0%` (`50/50`) | `60.0%` | `98.0%` | **`100.0%` (`50/50`)** | `100.0%` at every depth `r = 2, 3, 4, 5` (`80.9%–89.6%` budget). |
| QASPER Legacy `6K` (`n = 200`, A100) | `49.60` F1 | `33.40` | `43.90` | **`49.40` F1** | `99.6%` of dense (`48.4 / 49.0 / 49.4 / 49.4` at `r = 2..5`). |
| QASPER Legacy `6K` (`n = 200`, RTX PRO 6000) | `49.74` F1 | `35.30` | `43.67` | **`47.38` F1** | `95.3%` of dense at `65.9%` budget (`+12.08` vs. `window@5`). |
| QASPER Modern `10K` (`n = 200`, matched probe) | `50.96` F1 | — | `39.52` | **`47.23` F1** | `7/200` truncations (vs. `45`), `+7.71` vs. `v4_triad@5` (`p = 0.0002`). |
| `Meta-Llama-3.1-8B-Instruct` QASPER (`n = 200`, `r = 4`) | `43.10` F1 | `27.45` | `29.73` | **`41.51` F1** | `44.20 / 43.33 / 41.51` at `r = 2 / 3 / 4` (`llama31_8b_router_v3`). |

![Track A NIAH, QASPER & Frozen-KV Fidelity](results/track_a_rtx6000_dec2026_curves.png)

#### Ultra-Long-Context Systems & Weight-Space Inference (RTX PRO 6000 Blackwell)

| System Track | Baseline | DarkSnail Result | Key Guarantee |
| :--- | :--- | :--- | :--- |
| **Tiered Cold-KV + `EXPAND=12` + Morse-MAD (`256K`)** | `0.487 ms` / `416.0 MB` PCIe | **`0.279 ms` (`1.75x`) / `92.5 MB` (`4.50x` less)** | `93.98%` hit rate, `8.00x` burst, `0.0` gather error, `0 B` SSD writes. |
| **`5-bit (4+1)` Bit-Plane `Q8_0` LM Head (`B = 1`)** | `1.909 ms` (cuBLAS `bf16`) | **`1.286 ms` (`1.484x`, `777.5 tok/s`)** unrotated<br>`1.528 ms` (`1.249x`) rotated (`8.21 MiB`) | `99.97%` prune (`42–87 / 262,144` survivors); `100/100` `Q8` & `FP32` argmax parity (rotated). |
| **Fable `32K` Two-Hop Evaluation (`34,816` tok)** | `0.00` (`vanilla` / `expand`) | **`CLEAN_PASS` (rung `5/5`, `8.45 tok/s`)** | `1.00` two-hop offline recall under `morse_mad` (`0.00` decoy capture). |
| **Reversible `p-RoPE` / MLP Surgery (`24.66 KiB`)** | `0.625` max logit delta | **`0.0` exact revert error** | `92.4%–97.2%` contrastive energy in `q_nope` (`k_eq_v`-safe). |
| **Canonical 8-Family Goal-DSL `Stiefel-LoRA`** | `10.0%` (`8/80`) clean pass | **`93.75%` (`75/80`), `val_loss = 0.08945`** | `3.26x` lower NLL than non-canonical ordering; `0/56` rollbacks. |
| **5-Family POMDP DSL `Stiefel-LoRA` (`n = 100`)** | `49.0%` clean pass | **`91.0%` (offline APEX) / `90.0%` (+RLVR)** | Shared-prefix-masked APEX; `0/80` rollbacks. |
| **Rust SIMD `SparseRouteArena`** | Python/NumPy router | **`796,096 B` (`777.44 KB`), `0` heap allocs** | `5.96e-08` salience parity, `0.02488%` simulated BCM2712 LLd miss. |

![Tiered Cold-KV Decode Latency and DMA Coalescing](results/cold_kv_latency_and_coalescing.png)

![Bit-Plane Q8_0 LM Head Pruning and Latency](results/bitplane_lmhead_pruning_and_latency.png)

![Fable 32K High-Entropy Two-Hop Retrieval](results/fable_twohop_eval.png)

---

## 4. Active Checkpoints

Only current, verified delta-only `.safetensors` artifacts are listed below (all checksummed via `SHA256SUMS.txt` in each subdirectory). Historical milestone adapters remain under `checkpoints/` solely for backward-compatible reproduction of earlier papers and receipts.

| Active Sidecar Path | Size | Purpose |
| :--- | :---: | :--- |
| [`checkpoints/router_sidecars/gemma4_31b_router_v5_dec2026.safetensors`](checkpoints/router_sidecars/gemma4_31b_router_v5_dec2026.safetensors) | `29.11 MiB` | Current KV-grouped binary `D-LSA` sparse router for `google/gemma-4-31B-it` (`100%` NIAH at `r = 2..5`). |
| [`checkpoints/router_sidecars/llama31_8b_router_v3.safetensors`](checkpoints/router_sidecars/llama31_8b_router_v3.safetensors) | `11.56 MiB` | Cross-backbone triad topology router for `Meta-Llama-3.1-8B-Instruct`. |
| [`checkpoints/jepa_v04/spherical_fork_jepa_v04_wide.safetensors`](checkpoints/jepa_v04/spherical_fork_jepa_v04_wide.safetensors) | `19.84 MiB` | Unified `5.10M` wide `SphericalForkJEPASidecar` + calibrated `VLJEPACallosalGate` (`AUROC = 1.0000`). |
| [`checkpoints/jepa_v04/vljepa_callosal_gate_v04.safetensors`](checkpoints/jepa_v04/vljepa_callosal_gate_v04.safetensors) | `388.0 KiB` | Standalone `99K` `VLJEPACallosalGate` selective wake head. |
| [`checkpoints/weight_space_surgery/gemma4_lmhead_transform_5bit.safetensors`](checkpoints/weight_space_surgery/gemma4_lmhead_transform_5bit.safetensors) | `8.21 MiB` | Block-Hadamard + `PCA-8` rotation sidecar for `5-bit (4+1)` LM head (`100/100` `Q8` & `FP32` parity). |
| [`checkpoints/weight_space_surgery/gemma4_neuron_surgery_patch.safetensors`](checkpoints/weight_space_surgery/gemma4_neuron_surgery_patch.safetensors) | `24.66 KiB` | Reversible `L29/L35/L41` `q_nope` + MLP circuit edit patch (`0.0` revert error). |
| [`checkpoints/goal_dsl_v08/gemma4_arc3_v08_goal_dsl_stiefel_lora.safetensors`](checkpoints/goal_dsl_v08/gemma4_arc3_v08_goal_dsl_stiefel_lora.safetensors) | `18.60 MiB` | Current canonical 8-family `@goal_*` `Stiefel-LoRA` (`14/14` global modules `L23..L59`, `93.75%` val pass). |

---

## 5. Hub-and-Spoke Ecosystem

`projectdarksnail` is the **Hub** of a **15-repository architecture**: the Hub, the universal proof-carrying SIMD kernel (`triad-core`), and **13 standalone domain Spokes**. Fourteen of fifteen repositories carry `0 sorry` Lean 4 formalizations (`projectdarksnail` on `v4.36.0`; `13` sibling Lean repos on `v4.34.0-rc2`, standard axioms only), while `earthsnail` is pure Rust (`0` external runtime crates, `5/6` `#![forbid(unsafe_code)]`) verified with Miri (`0` UB) and cross-ISA lockstep. Static-arena crates are evaluated via 50M-reference BCM2712 Cortex-A76 cache simulation (not physical Raspberry Pi 5 hardware). Full matrix: [`DARKSNAIL_ATLAS.md`](DARKSNAIL_ATLAS.md).

| Repository | Version | Role | Domain & Core Capabilities | Formal, Memory & Assurance Highlights |
| :--- | :---: | :---: | :--- | :--- |
| [`projectdarksnail`](https://github.com/sneed-and-feed/projectdarksnail) | `v0.8.1` | Hub | Bi-hemispheric sparse attention (`gemma-4-31B-it`, `Llama-3.1-8B`), Cold-KV/`5-bit` LM head, `Stiefel-LoRA`, embodied ARC-AGI-3 agent & HTML5 studio | Lean 4 `v4.36.0` (`3,929` LOC, `193` thms, `0 sorry`), `484` pytest, `SparseRouteArena` (`796,096 B`) |
| [`triad-core`](https://github.com/sneed-and-feed/triad-core) | `v0.1.2` | Kernel | Universal `#![no_std]` Quad-SIMD Lie-group & Morse kernel (`AVX2+FMA`/`SSE2`/`NEON`/`WASM32`), `25` C-ABI symbols (`17.16x` geomean vs. NumPy) & 3D Canvas studio | Lean 4 (`1,198` LOC, `45` thms), `TriadUniversalArena` (`894,912 B`), Miri `0` UB, `17` PBT, `8/8` mutants, `0.0280%` LLd sim |
| [`stylo`](https://github.com/sneed-and-feed/stylo) | `v0.2.2` | Spoke | Zero-weight 240–9,400+ FPS EO/IR optical video tracker & closed-loop 6-DOF terminal GNC (`15` C-ABI) + Canvas studio | Lean 4 (`836` LOC, `32` thms), `TrackerStateArena` (`677,952 B`), Miri `0` UB, `16` lib + `21` PBT + `28` py, `0.0212%` LLd sim |
| [`robosnail`](https://github.com/sneed-and-feed/robosnail) | `v0.1.2` | Spoke | Embodied manipulation & ROS 2 kernel: `SE(2)/SE(3)` contact-chain sheaves, 2mm cable glare filter, online `so(16)` Cayley TTT & WebGL2 studio | Lean 4 (`833` LOC, `32` thms), `RoboSnailArena` (`731,456 B`), `11` C-ABI, Miri `0` UB, `6` lib + `8` PBT + `6` py, `0.0229%` LLd sim |
| [`lob-triad`](https://github.com/sneed-and-feed/lob-triad) | `v0.1.2` | Spoke | Level-3 limit order book tomography: quote-flicker quarantine, 3-pt Morse glitch/sweep gate, `135,985` ticks/s & WebGL2 studio | Lean 4 (`1,006` LOC, `26` thms), `LOBStateArena` (`254,720 B`), `10` C-ABI, Miri `0` UB, `11` lib + `12` PBT + `13` py, `0.0080%` LLd sim |
| [`toposnail`](https://github.com/sneed-and-feed/toposnail) | `v0.2.2` | Spoke | 3D anisotropic topology optimization & blind CAD-to-bionic `.STL`/`.OBJ` engine (`SO(6)` rotors, `b_2 = 0` voids) + 3D Canvas studio | Lean 4 (`832` LOC, `32` thms), `TopoStateArena` (`1,472,448 B`), `13` C-ABI, Miri `0` UB, `8` lib + `8` PBT + `74` py, `0.0460%` LLd sim |
| [`quakesnail`](https://github.com/sneed-and-feed/quakesnail) | `v0.1.2` | Spoke | Real-time 3D earthquake early warning, phase picking, damped Huber-IRLS raytracing (`0` glitch triggers) & WebGL2 studio | Lean 4 (`902` LOC, `24` thms), `QuakeSnailArena` (`1,758,016 B`), `12` C-ABI, Miri `0` UB, `10` lib + `12` PBT + `307` py, `0.0549%` LLd sim |
| [`g3vm`](https://github.com/sneed-and-feed/g3vm) | `v0.7.0` | Spoke | 3D geological velocity, TTI elastic, lunar dielectric & global crust-to-core LET modeler (`83.9%–95.8%` RMSE drop) + 3D Canvas studio | Lean 4 (`822` LOC, `32` thms), Z-slab streaming (`42.7–97.1 KB` LET heap, `< 35 MB` ceiling), `27` pytest |
| [`bmhd`](https://github.com/sneed-and-feed/bmhd) | `v0.4.0` | Spoke | 3D non-stellarator-symmetric ideal MHD & Flow-MRxMHD (`SPEC`) equilibrium solver + 3D Canvas studio | Lean 4 (`1,006` LOC, `26` thms), Z-slab streaming (`2.33 MB` active `tracemalloc`, `< 35 MB` ceiling), `67` pytest |
| [`oatse`](https://github.com/sneed-and-feed/oatse) | `v0.2.1` | Spoke | 3D/4D ocean acoustic thermocline, SOFAR shadow-zone refraction & SAS seabed impedance engine + 3D Canvas studio | Lean 4 (`816` LOC, `32` thms), Z-slab streaming (`1.30–1.60 MB` active `tracemalloc`, `< 35 MB` ceiling), `25` pytest |
| [`astrosnail`](https://github.com/sneed-and-feed/astrosnail) | `v0.2.2` | Spoke | Time-domain astrophysics outlier triage, crowded-field astrometry & 3D cosmic-web tomography (`1,088` FPS) + 3D Canvas studio | Lean 4 (`697` LOC, `25` thms), `AstroSnailArena` (`1,012,352 B`), `18` C-ABI, Miri `0` UB, `15` lib + `9` PBT + `749` py |
| [`cellsnail`](https://github.com/sneed-and-feed/cellsnail) | `v0.3.2` | Spoke | 1D chromosomal CNV & focal amplicon detection for single-cell genomics (`F_edge = 0.971`) + WebGL2 studio | Lean 4 (`1,367` LOC, `43` thms), `CellSnailArena` (`1,303,360 B`), `34` C-ABI, Miri `0` UB, `22` lib + `15` PBT + `577` py, `0.0407%` LLd sim |
| [`netsnail`](https://github.com/sneed-and-feed/netsnail) | `v0.2.2` | Spoke | Deterministic 128 Hz multiplayer netcode, `320 KB` sub-tick rewind, voxel DDA & anti-DMA PVS + WebGL2/WASM32 studio | Lean 4 (`421` LOC, `16` thms), `NetTwinArena` (`1,572,864 B`), `26` C-ABI / `27` WASM, Miri `0` UB, `14` lib + `12` PBT + `26` py |
| [`fortchuck`](https://github.com/sneed-and-feed/fortchuck) | `v0.2.2` | Spoke | Zero-alloc coupled Box/Simplex × Multi-Stiefel quasi-Newton optimizer (Fortran 2018 + ANSI C99 + Python, `16`-thread OpenMP, `100%` blind solve rate) | Lean 4 (`2,074` LOC, `15` thms), caller `work`/`iwork` (`0` heap via `nm -u`), `8` C-ABI (`fortchuck.h`), `58` pytest + F2018 |
| [`earthsnail`](https://github.com/sneed-and-feed/earthsnail) | `v0.1.0` | Spoke | Zero-dependency pure-Rust seismology workbench (SAC/MiniSEED/StationXML/TauP/FDSN/SeedLink) + WebGL2/WASM32 studio | `0` external runtime crates (`5/6` `#![forbid(unsafe_code)]`), `3.68 MiB` RSS (`53.2x` vs. ObsPy), `33` C-ABI / `36` WASM, Miri `0` UB, `113` tests |

---

## 6. Repository Structure

```text
darksnail/
├── .github/workflows/ci.yml                 # CPU CI: GFM audit, Lean static gate, Rust tests, native smoke gates
├── checkpoints/                             # Checksummed delta-only .safetensors sidecars (active + archived)
│   ├── goal_dsl_v08/                        # Active canonical 8-family @goal_* Stiefel-LoRA (18.60 MiB)
│   ├── jepa_v04/                            # Active wide Fork-JEPA (19.84 MiB) + VL-JEPA gate (388 KiB)
│   ├── router_sidecars/                     # Active gemma4 v5 (29.11 MiB), llama31 v3 (11.56 MiB) + archived v4
│   ├── weight_space_surgery/                # Active 5-bit LM-head transform & surgery patch + archived LoRAs
│   └── goal_dsl_{v05,v061,v07}/             # Archived milestone adapters retained for receipt reproduction
├── darksnail/                               # Core Python package (34 modules)
│   ├── __init__.py                          # Public package exports
│   ├── _sparse_native.py                    # Zero-copy ctypes bridge to #![no_std] Rust SparseRouteArena
│   ├── antenna.py                           # ZenoAmygdalaController, FPRM halting & System-2 schedule adaptor
│   ├── arc3.py                              # Flat facade re-exporting the 7 modular arc3_* submodules
│   ├── arc3_primitives.py                   # Leaf grid/algebraic primitives (tropical, GF(q), Hungarian, Tarjan)
│   ├── arc3_perception.py                   # TemporalClockContentSplitter, Beltrami medoids, W1 & role distillation
│   ├── arc3_sheaf.py                        # ContactGraphSheaf, Hopcroft FSA & TropicalStateLatchSheaf
│   ├── arc3_dreamer.py                      # RelationalOperatorDreamer & SE(2) x FSA forward model induction
│   ├── arc3_neural.py                       # Arc3EpisodicBeltramiShell, MagicNorm, HRM core & amygdala router
│   ├── arc3_world_model.py                  # DarkSnailArc3WorldModel (graph quotienting, latches & planning)
│   ├── arc3_agent.py                        # DarkSnailArc3Agent orchestration, wake gates & CI fallback
│   ├── arc3_system2.py                      # Multimodal Gemma 4 31B bridge, @goal_* compiler, best-of-K decoding
│   ├── arc3_external_baselines.py           # Zero-leakage domain-agnostic ARC-AGI-3 baseline agents
│   ├── auto_finetune.py                     # Riemannian Stiefel-LoRA, shared-prefix-masked APEX & RLVR
│   ├── bitplane_lmhead.py                   # Exact 2-stage 4-bit & 5-bit (4+1) bit-plane Q8_0 Triton LM head
│   ├── click_laws_v7.py                     # Clock-synced & playfield-scoped ComponentClickDreamer
│   ├── cold_kv.py                           # Tiered VRAM -> Pinned RAM -> Read-Only mmap Cold-KV cache
│   ├── debias.py                            # Anisotropic cone debiasing utilities
│   ├── external_sparse_baselines.py         # Iso-budget external sparse-attention / KV-cache baselines
│   ├── fable_eval.py                        # 32K high-entropy two-hop Fable generator & 6-rung grader
│   ├── gcs_fast_loader.py                   # Parallel bounded-RAM byte-range safetensors loader
│   ├── gemma4.py                            # Gemma 4 p-RoPE splitter, SurgicalGemma4Attention & Stiefel-AdamW
│   ├── goal_distiller_v5.py                 # CrossLevelRelationalGoalDistiller, PrefixTabu, D4 Pruner & Beam
│   ├── hooks.py                             # Composable mechanistic interpretability & steering forward hooks
│   ├── jepa_sidecar.py                      # SphericalForkJEPASidecar, SIGReg, SVReg, Causal-JEPA & VL-JEPA gate
│   ├── json_strict.py                       # Strict JSON schema/serialization helpers
│   ├── longbench.py                         # LongBench QASPER, Wagner probe & 50-position Banal NIAH
│   ├── macro_options_v6.py                  # MacroOptionCompiler, CausalSubgoalStack & OptionLevelBeamPlanner
│   ├── neuron_surgery.py                    # Gemma4ArchitectureGuard & bit-exact reversible circuit edits
│   ├── readout.py                           # Skew-symmetric triad readout, 201-ch spectral field & RoPE2D medoids
│   ├── shell.py                             # BeltramiCallosalShell & ARC-AGI-1 shape/pullback descriptors
│   ├── synthetic_pomdp_curriculum.py        # Zero-leakage canonical 8-family synthetic @goal_* POMDP curriculum
│   ├── weight_space.py                      # Orthogonal Block-Hadamard + PCA-8 LM-head rotation & sidecar I/O
│   └── window_expand.py                     # EXPAND=12 + 3-point Morse-MAD DMA coalescing selector
├── data/arc_agi_3_environments/             # 25 public offline ARC-AGI-3 games (183 levels; read-only benchmark)
├── docs/                                    # Index (README.md), specs, baseline protocol & results ledger
├── environment_files/                       # Reference ARC-AGI-3 environment bundles (re86, sk48)
├── formalization/                           # Lean 4 v4.36.0 (4 files, 3,929 LOC, 193 public thms, 0 sorry)
│   ├── BlockBridge.lean
│   ├── ColdKVBitPlane.lean
│   ├── OcclusionTriad.lean
│   └── WeightSpaceSurgery.lean
├── llama_surgery/                           # Llama 3.1 surgical attention, adelic cache, QAT & topology router
├── notebooks/                               # 13 reproducible Colab & headless Cloud Run GPU notebooks
│   ├── darksnail_v08_best_of_k_click_colab.ipynb           # Current ARC-AGI-3 4-arm & 8-family LoRA suite
│   ├── darksnail_longctx_hyperopt_colab.ipynb              # Cold-KV 64K-256K, Bit-Plane Q8_0 & 32K Fable
│   ├── darksnail_weight_space_surgery_overnight_colab.ipynb # 5-bit LM head, p-RoPE surgery & Loop B
│   └── darksnail_{v04..v07,arc3,bridge_aware_r5,dec2026_research,v2,verified_block_sparse,weight_space_surgery}_colab.ipynb
├── papers/                                  # darksnail_v2_preprint.md & darksnail_gemma4_arc3_preprint.md
├── results/                                 # Verified JSON receipts, predictions, plots & historical archives
├── rust/darksnail_sparse_rs/                # #![no_std] Rust SIMD SparseRouteArena + C header (darksnail_sparse.h)
├── scripts/                                 # Evaluators, profilers, theorem/cache audits & GFM math linter
│   └── gcp_gpu_runner/                      # Headless Cloud Run RTX PRO 6000 Dockerfile, runner & templates
├── studio/darksnail_portable_studio.html    # Zero-install offline HTML5 Canvas studio
├── tests/                                   # 31 pytest suites (484 collected unit & integration tests)
├── ultrametric/                             # Triton block-sparse prefill (HiLS) & JSSA/CVSA/CertKV decode
├── CITATION.cff                             # Citation metadata
├── DARKSNAIL_ATLAS.md                       # Unified 15-repo theorem-to-silicon verification atlas
├── LICENSE                                  # CC0 1.0 Universal
└── pyproject.toml                           # Package metadata (darksnail 0.8.1)
```

---

## 7. Quickstart, Tests & Citation

### Install & Verify

```bash
pip install -e . pytest
pytest -v
python scripts/audit_gfm_math.py README.md DARKSNAIL_ATLAS.md docs/EXPERIMENT_RESULTS.md docs/DARKSNAIL_V08_BEST_OF_K_CLICK.md
```

### Key CLI Workflows

```bash
# ARC-AGI-1 public evaluation (400 tasks)
python scripts/evaluate_darksnail_arc.py

# ARC-AGI-3 25-game CPU evaluation (current v0.8.1 flags)
python scripts/evaluate_darksnail_arc3.py --condition darksnail_v2_arc3 \
  --system2-mode symbolic_offline --enable-jepa-sidecar \
  --enable-v05-stall-solver --enable-v06-macro-causal \
  --enable-v07-falsification-click --enable-v08-best-of-k-click \
  --seed 0 --max-actions 1000

# BCM2712 simulated cache audit & BlockBridge numerical checks
python scripts/verify_bcm2712_cache.py --spoke darksnail --refs 50000000 --no-write
python scripts/verify_block_bridge_theorems.py
```

For full GPU evaluation of `google/gemma-4-31B-it` on Colab or headless Cloud Run RTX PRO 6000, see [`scripts/gcp_gpu_runner/README.md`](scripts/gcp_gpu_runner/README.md) and [`notebooks/darksnail_v08_best_of_k_click_colab.ipynb`](notebooks/darksnail_v08_best_of_k_click_colab.ipynb).

### Mechanistic Interpretability Hooks (`darksnail.hooks`)

[`darksnail/hooks.py`](darksnail/hooks.py) packages residual-stream extraction, norm-preserving `so(M)` activation steering, anisotropic cone debiasing, and `p-RoPE` subspace separation as zero-training PyTorch forward hooks managed by `DarkSnailHookSession`:

```python
from darksnail import (
    AllButTheTopGramHook,
    BeltramiShellProbeHook,
    DarkSnailHookSession,
    PRoPESubspaceHook,
    SphericalLieSteeringHook,
)

probe = BeltramiShellProbeHook(outlier_budget=16, condensed_budget=16, isometric_target_dim=4096)
steerer = SphericalLieSteeringHook(subspace_dim=64, dt=0.15)
gram = AllButTheTopGramHook(
    goal_span=(0, 128),
    candidate_spans=[(128, 136), (136, 144), (144, 152)],
    alpha_callosal=0.65,
)
prope = PRoPESubspaceHook(head_dim=512, partial_rotary_factor=0.25, layout="hf_split_half")

# Auto-detects Llama (L=16) or Gemma 4 Global (L=29) and removes all hooks on exit:
with DarkSnailHookSession(model, hooks=[probe, steerer, gram, (29, prope)]):
    _ = model(input_ids)

telemetry = probe.last_telemetry       # condensed_shell (B, 32, 4096), tier1_outlier_indices, zeno_flux_phi_lh
resonances = gram.last_telemetry       # gram_resonances, p_callosal, relu_callosal_margin
```

### Citation

```bibtex
@software{projectdarksnail_2026,
  author       = {Cohen, Noah},
  title        = {Project DarkSnail: Bi-Hemispheric x Ultrametric Triad Synthesis},
  year         = {2026},
  version      = {0.8.1},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.23497692},
  url          = {https://doi.org/10.5281/zenodo.23497692}
}
```

### License

Dedicated to the public domain under the [Creative Commons CC0 1.0 Universal](LICENSE) legal code.
