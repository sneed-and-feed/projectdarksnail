# Project DarkSnail — Bi-Hemispheric $\times$ Ultrametric Triad Synthesis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23497692.svg)](https://doi.org/10.5281/zenodo.23497692)
[![CI](https://github.com/sneed-and-feed/projectdarksnail/actions/workflows/ci.yml/badge.svg)](https://github.com/sneed-and-feed/projectdarksnail/actions/workflows/ci.yml)
[![Lean 4 Verified](https://img.shields.io/badge/Lean_4_v4.36.0-174_Theorems_(0_Sorry)-brightgreen)](#2-lean-4-formal-verification)
[![Pytest](https://img.shields.io/badge/tests-433%20passed-brightgreen)](#7-quickstart-tests--citation)
[![ARC-AGI-1](https://img.shields.io/badge/ARC--AGI--1_Eval-38.00_%2F_400_(9.50%25)-blue)](#3-arc-agi-1--arc-agi-3-benchmarks)
[![ARC-AGI-3 Interactive](https://img.shields.io/badge/ARC--AGI--3_25_Games-71%20%2F%20183%20Levels%20(38.80%25)%20%7C%205%20Wins%20%7C%2022.75%25%20RHAE-purple)](#3-arc-agi-1--arc-agi-3-benchmarks)
[![DarkSnail v0.5 Goal Solver](https://img.shields.io/badge/v0.5_Goal_Solver-71%2F183_%7C_First_Live_VLM_Solve_%7C_0_Regressions-teal)](#4-darksnail-v04-jepa--v05-stall-activated-goal-solver)
[![Gemma 4 31B Sparse](https://img.shields.io/badge/Gemma--4--31B_r%3D5-100%25_NIAH_%7C_4.50x_Less_PCIe_%7C_32K_Fable_PASS-orange)](#5-long-context-sparse-attention-cold-kv--weight-space-surgery)
[![License: CC0-1.0](https://img.shields.io/badge/License-CC0_1.0-lightgrey.svg)](LICENSE)

**Project DarkSnail (`v0.5.0`)** unifies the surgical ultrametric attention topology of [`sparse-ai` (`Llama Surgery`)](https://github.com/sneed-and-feed/sparse-ai/blob/main/papers/llama_surgery.md), the heterogeneous transcallosal System 1 / System 2 architecture of [`brain-ai` (`BiHemisphericBrain`)](https://github.com/sneed-and-feed/brain-ai/blob/main/docs/preprint/bihemispheric_ai_preprint.tex), spherical Joint-Embedding Predictive Architecture (JEPA) cross-pollination, and stall-activated relational + executable `@goal_*` VLM goal distillation across frozen **`google/gemma-4-31B-it`** ($L=60$ heterogeneous `5:1` Local/Global layers, $d=5376$, `global_head_dim=512`, `H_kv_global=4`, `attention_k_eq_v=True`, 25% `p-RoPE` on Global layers `[5, 11, 17, 23, 29, 35, 41, 47, 53, 59]`, `arXiv:2607.02770`) and **`Meta-Llama-3.1-8B-Instruct`** ($L=32, d=4096$, `bfloat16`) backbones.

### Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Lean 4 Formal Verification](#2-lean-4-formal-verification)
3. [ARC-AGI-1 & ARC-AGI-3 Benchmarks](#3-arc-agi-1--arc-agi-3-benchmarks)
4. [DarkSnail v0.4 JEPA & v0.5 Stall-Activated Goal Solver](#4-darksnail-v04-jepa--v05-stall-activated-goal-solver)
5. [Long-Context Sparse Attention, Cold-KV & Weight-Space Surgery](#5-long-context-sparse-attention-cold-kv--weight-space-surgery)
6. [Hub-and-Spoke Ecosystem & Hardware Assurance](#6-hub-and-spoke-ecosystem--hardware-assurance)
7. [Quickstart, Tests & Citation](#7-quickstart-tests--citation)

### Key Documents & Reproducible GPU Suites

- **Research Preprints:** [`papers/darksnail_v2_preprint.md`](papers/darksnail_v2_preprint.md) (Core Bidirectional Synthesis) & [`papers/darksnail_gemma4_arc3_preprint.md`](papers/darksnail_gemma4_arc3_preprint.md) (Scaling to Gemma 4 31B & Embodied Interactive Fluid Intelligence on ARC-AGI-3)
- **Technical Specifications:** [`docs/DARKSNAIL_V05_STALL_GOAL_SOLVER.md`](docs/DARKSNAIL_V05_STALL_GOAL_SOLVER.md) (`v0.5.0` Stall-Activated Goal Solver & `71/183` 4-Arm Ablation), [`docs/DARKSNAIL_V04_JEPA_CROSS_POLLINATION.md`](docs/DARKSNAIL_V04_JEPA_CROSS_POLLINATION.md) (`v0.4.0` JEPA Cross-Pollination & 4-Arm Ablation), [`docs/DARKSNAIL_GEMMA4_31B_ARCHITECTURE.md`](docs/DARKSNAIL_GEMMA4_31B_ARCHITECTURE.md), [`docs/VERIFIED_BLOCK_SPARSE_KERNEL.md`](docs/VERIFIED_BLOCK_SPARSE_KERNEL.md), [`docs/WEIGHT_SPACE_SURGERY_AND_STIEFEL_LORA.md`](docs/WEIGHT_SPACE_SURGERY_AND_STIEFEL_LORA.md), [`docs/EXPERIMENT_RESULTS.md`](docs/EXPERIMENT_RESULTS.md), & [`DARKSNAIL_ATLAS.md`](DARKSNAIL_ATLAS.md)
- **Interactive Colab & GCP Cloud Run GPU Suites:** [`notebooks/darksnail_v05_goal_solver_colab.ipynb`](notebooks/darksnail_v05_goal_solver_colab.ipynb) (`v0.5.0` Option 3 + Option 4 Executable `@goal_*` + Goal-DSL `Stiefel-LoRA` + `71/183` 4-Arm Suite), [`notebooks/darksnail_v04_jepa_colab.ipynb`](notebooks/darksnail_v04_jepa_colab.ipynb) (`v0.4.0` Spherical Fork-JEPA + VL-JEPA Callosal Gate + 4-Arm Suite), [`notebooks/darksnail_weight_space_surgery_overnight_colab.ipynb`](notebooks/darksnail_weight_space_surgery_overnight_colab.ipynb) (Pillar 4 Overnight: `5-bit 4+1` LM Head `1.484x` vs. cuBLAS, `p-RoPE` Surgery, `n=200` QASPER Ablation, `91%` B1 / `90%` B2 Loop B `Stiefel-LoRA`), [`notebooks/darksnail_longctx_hyperopt_colab.ipynb`](notebooks/darksnail_longctx_hyperopt_colab.ipynb) (Tiered Cold-KV `64K–256K`, Bit-Plane `Q8_0` LM Head, Fable `32K` Two-Hop), [`notebooks/darksnail_dec2026_research_colab.ipynb`](notebooks/darksnail_dec2026_research_colab.ipynb), [`notebooks/darksnail_v2_colab.ipynb`](notebooks/darksnail_v2_colab.ipynb), [`notebooks/darksnail_arc3_colab.ipynb`](notebooks/darksnail_arc3_colab.ipynb), [`notebooks/darksnail_bridge_aware_r5_colab.ipynb`](notebooks/darksnail_bridge_aware_r5_colab.ipynb), [`notebooks/darksnail_verified_block_sparse_colab.ipynb`](notebooks/darksnail_verified_block_sparse_colab.ipynb), & [`scripts/gcp_gpu_runner/`](scripts/gcp_gpu_runner/) (headless NVIDIA RTX PRO 6000 Blackwell `sm_120` Cloud Run runner)

---

## 1. Architecture Overview

| Bottleneck in `brain-ai` / `sparse-ai` | Mathematical / Systems Primitive | Project DarkSnail Module & Verified Outcome |
| :--- | :--- | :--- |
| 1. Uniform Sequence Dilution & Dynamic Shape Ceiling (`lh_cache.py`): `adaptive_avg_pool1d(raw_latents, 32)` dilutes rule tokens (`0.0306` cosine); 7-rule geometry misses `51 / 419` dynamic-shape pairs. | Beltrami Triad-Flux Outlier Shielding, Adelic Medoids & Topological Enclosure Descriptors (`adelic_cache.py`, `OcclusionTriad.lean`). | [`darksnail.shell.BeltramiCallosalShell`](darksnail/shell.py), [`darksnail.gemma4.Gemma4BeltramiCallosalShell`](darksnail/gemma4.py), & [`infer_arc_output_shape_beltrami`](darksnail/shell.py): Two-tier `(B, 32, 4096)` extraction (`1.0000` spike cosine, Global Layer-29 `5376 -> 4096` row-orthonormal isometric bridge on Gemma 4 31B) + `419 / 419` (`100.00%`) evaluation shape prediction (`393 / 416` = `94.47%` out-of-sample on training split). |
| 2. Symmetric Readout Tie & Idle `delta_z` Coordinates (`callosum.py`): Only $2,498 / 8,192$ coordinates of `delta_z` in $\mathbb R^{16 \times 512}$ are active; symmetric spatial bases tie on 2-color occlusions. | Skew-Symmetric Bilinear Triad Operator, Multi-Step Spherical Cascade & 2D Spectral Field (`OcclusionTriad.lean`). | [`DarkSnailCanvasReadout`](darksnail/readout.py), [`ContinuousSpectralFieldReadout`](darksnail/readout.py), & [`SlowFastTriadCascade`](darksnail/readout.py): Harvests all `8,192 / 8,192` (`100.0%`) coordinates of `delta_z` across $\mathfrak{so}(12)$ triad occlusion breaking, 201-channel 2D DCT-II/multi-bounce ray/Jordan-enclosure basis `Phi_spec`, and multi-step $K \in \lbrace 1, 4, 8, 16 \rbrace$ $\mathfrak{so}(8)$ spherical unrolling (`0.000e+00` radial drift). |
| 3. Static Amygdala Cosine Conflict (`amygdala.py`): 512-D cosine conflict concentrates in $[0.441, 0.449]$, acting only as a static domain gate. | Live Zeno Triad Flux, LCA Depth Variance & Adaptive Unroll Dispatch (`speculative.py`, `antenna.py`). | [`darksnail.antenna.ZenoAmygdalaController`](darksnail/antenna.py): Combines multi-prime Zeno triad flux, LCA depth variance, and Step-0 demo gradients to schedule $(N_{\mathrm{TTA}} \in [0, 40], K \in \lbrace 1, 4, 8, 16 \rbrace, \eta, \lambda_{\mathrm{anchor}}, q_{\mathrm{ray}})$. |
| 4. Pointer-Reuse Cache Collision on Multi-Pair Tasks: `_basis_cache` keyed solely on `int(inputs.data_ptr())` returned Test Pair 0's spatial basis when PyTorch reused the freed tensor address on Test Pair 1. | Content-addressed cryptographic digest (`hashlib.blake2b`) over grid tensor bytes and per-sample `target_hw`. | Fixed in [`darksnail/readout.py`](darksnail/readout.py) and [`brain-ai/brain_ai/models/callosum.py`](https://github.com/sneed-and-feed/brain-ai/blob/main/brain_ai/models/callosum.py), upgrading half-solved multi-pair ARC tasks (`5d2a5c43`, `6ea4a07e`, `e345f17b`) from $0.50 \to 1.00$. |
| 5. Deep-Sparsity ($r \ge 3$) Long-Context Degradation & Sub-35% ($r \ge 5$) Router Starvation: Multi-token decode steps lose peripheral citations at $r = 3, 4$, while bridge-blind KL warmup wastes tree branches on shielded outlier spikes at $r \ge 5$ (`68.0%` NIAH recall in `v0.2.0`). | p-RoPE 75% `k_nope` Subspace Routing, KV-Grouped Binary `D-LSA` + `Stiefel-AdamW` + `SAS` Residual Calibration, 16-pt IG Blind-Head 4-Bit Max-Scoring, `HiLS` Causal Landmarks & `JSSA`/`CVSA`/`CertKV` Decode (`BlockBridge.lean`, `gemma4.py`). | [`darksnail.gemma4.SurgicalGemma4Attention`](darksnail/gemma4.py) & [`ultrametric.block_sparse_kernel`](ultrametric/block_sparse_kernel.py): `30 MB` `v5` sidecar (`2.7x` smaller than `82 MB` `v4`) achieves `100.0%` (`50/50`) Banal NIAH recall across ALL depths $r \in \lbrace 2, 3, 4, 5 \rbrace$ (`+32.0%` at $r=5$ vs. `v0.2.0`), `49.4` QASPER Legacy-6K F1 at $r=5$ (`99.6%` of dense `49.6`; `v4_triad@5` lifted `29.85 -> 43.9`), and `44.66` vs. `41.59` (`+3.07` F1) on `10K` QASPER (`n_truncated = 7` vs. `45`). |
| 6. Embodied Interactive Exploration, Multi-Body Contact Mechanics & $\mathrm{SE}(2) \times \mathrm{FSA}$ Synthesis on ARC-AGI-3: HUD countdowns poison novelty caches; $64 \times 64$ click-and-step games require multi-body contact mechanics, non-local latch closure, elastic-anvil Minkowski routing, and group synthesis without game-ID heuristics. | Tri-Channel `TemporalClockContentSplitter`, `ContactGraphSheaf`, Unstranded `TropicalStateLatchSheaf` + Petri-Net P/T-Invariants, $\mathrm{GF}(q)$ Linear Solvers, Elastic-Anvil Configuration BFS & Retrodiction-Gated Multimodal `SARBLOH`/`OPINE` System-2 (`arc3.py`, `arc3_system2.py`). | [`darksnail.arc3.DarkSnailArc3Agent`](darksnail/arc3.py): Solves **`69 / 183` levels (`37.70%`, `+6` vs. `v0.2.0`)** across all `25 / 25` games (`100.0%` coverage, **`0` regressions** under live Gemma 4 31B across `225` VLM calls) and wins `5 / 25` (`20.0%`) full games (`sb26` `8/8`, `cn04` `6/6`, `tr87` `6/6`, `sk48` `8/8`, `re86` `8/8`; `ka59` `5/7`, `wa30` `5/9`; **`22.744%` Official RHAE Score**, `+2.82 pp` over `v0.2.0`). |
| 7. Ultra-Long-Context (`64K–256K`) PCIe Thrashing, Exact Vocabulary Bottleneck & High-Entropy Two-Hop Recall: Random sparse block fetches scatter PCIe DMAs (`~1.0x` burst); full `262,144`-vocab LM head dominates memory bandwidth on edge GPUs; recency-biased selectors miss early-depth needles (`5%` depth). | Tiered `VRAM -> Pinned RAM -> Read-Only mmap` Cold-KV Cache, Contiguous `EXPAND=12` + 3-Point Morse-MAD Shielded Coalescing, Exact 2-Stage Bit-Plane `Q8_0` Cauchy-Schwarz Pruning (`softcap`-monotonic), & 6-Rung Fable Two-Hop Evaluator (`ColdKVBitPlane.lean`). | [`darksnail/cold_kv.py`](darksnail/cold_kv.py), [`darksnail/window_expand.py`](darksnail/window_expand.py), [`darksnail/bitplane_lmhead.py`](darksnail/bitplane_lmhead.py), & [`darksnail/fable_eval.py`](darksnail/fable_eval.py): At `256K` on RTX PRO 6000, cuts PCIe traffic **`4.50x`** (`416.0 -> 92.5 MB`), evictions **`4.50x`** (`832 -> 185`), and decode latency **`1.75x`** (`0.487 -> 0.279 ms` p50, `8.00x` burst, `0 B` SSD writes); `100/100` bit-exact `Q8_0` LM head argmax parity on live Gemma 4 `[262144, 5376]`; **`CLEAN_PASS` (rung 5/5)** on live `34,816`-token Gemma 4 Fable two-hop (`8.45 tok/s`, `100%` offline `morse_mad` vs. `0%` `vanilla`/`expand`). |
| 8. Bandwidth-Bound `262K`-Vocab Decode, Reversible `p-RoPE` Circuit Edits & Zero-Leakage System-2 DSL Synthesis: `4-bit` bit-plane pruning stalls (`25.9%` prune, `2.14 ms`); full-model fine-tuning breaks Cloud Run `tmpfs` caps; naive negative push collapses shared DSL prefixes. | `5-bit (4+1)` Fused Bit-Plane Triton Kernels + Block-Hadamard/PCA-8 Rotation, Reversible `q_nope`/MLP Surgery (`k_eq_v`-Safe), & Riemannian `Stiefel-LoRA` with Shared-Prefix-Masked APEX + On-Policy RLVR (`WeightSpaceSurgery.lean`). | [`darksnail/weight_space.py`](darksnail/weight_space.py), [`darksnail/neuron_surgery.py`](darksnail/neuron_surgery.py), [`darksnail/auto_finetune.py`](darksnail/auto_finetune.py), & [`darksnail/synthetic_pomdp_curriculum.py`](darksnail/synthetic_pomdp_curriculum.py): **`5-bit (4+1)` Unrotated LM head hits `1.286 ms` (`1.484x` faster than cuBLAS `bf16`, `0 B` transform, `99.97%` `B=1` prune)** (`1.528 ms` / `1.249x` with `100/100` exact `Q8`/`FP32` parity); `24.66 KiB` surgery patch (`0.0` exact revert, `92–97%` `q_nope` energy); Loop B `Stiefel-LoRA` (`18.60 MiB`, both B1 & B2 pinned) lifts `n=100` held-out 5-family POMDP DSL synthesis **`49.0% -> 91.0%` Stage B1 (`+42.0 pp`) / `90.0%` Stage B2 (`+41.0 pp`, `0/80` rollbacks)**. |
| 9. `v0.4.0` Excessive Multimodal System-2 Wake Latency & Unregularized Latent Rollout Drift: Heuristic wakeups burn `225` live 31B VLM calls (`1,033s` in `v0.3.0`); naive latent world models collapse on dormant slots or drift off $S^{15}$. | `VLJEPACallosalGate` Selective Decoding + 1-Prefill Fix, `SphericalForkJEPASidecar` ($\mathfrak{so}(16)$ Cayley + `LeWM` `SIGReg`), `Slow SVReg` + `Causal-JEPA` Slot Masking, `Drift-JEPA` Tangent Recovery & Split-Conformal `Wagner` (`OcclusionTriad.lean` Thm 14). | [`darksnail/jepa_sidecar.py`](darksnail/jepa_sidecar.py) & [`darksnail/arc3_system2.py`](darksnail/arc3_system2.py): Stage 4 RTX PRO 6000 4-arm ablation holds spotless **`69 / 183` (`22.7440%` RHAE, `0` regressions across all 4 arms)** while cutting VLM calls **`-36.0%` (`225 -> 144`)**, cutting wall time **`-15.2%` vs. Arm B / `-21.2%` vs. `v0.3.0` (`814.78s`)**, hitting **`1.0000` AUROC / `0.0000` FA**, and maintaining **`1.192e-7` radial drift** across `19,484` forks (`~0 B` tmpfs GCS stream). |
| 10. `v0.5.0` Symbolic `69 / 183` Solve Ceiling & Passive System-2 Action Priors: Stalled ARC-AGI-3 levels repeat reset prefixes and passive VLM action biases fail to unlock new solves. | Stall-Activated `CrossLevelRelationalGoalDistiller`, `CrossResetPrefixTabu`, `ActionEquivalencePruner`, `StallGuidedBeamPlanner`, & Executable 6-Schema `@goal_*` VLM Heuristic Compiler + Goal-DSL `Stiefel-LoRA`. | [`darksnail/goal_distiller_v5.py`](darksnail/goal_distiller_v5.py) & [`darksnail/arc3_system2.py`](darksnail/arc3_system2.py): Stage 2 RTX PRO 6000 4-arm ablation climbs **`69 -> 70 -> 71 / 183` (`38.80%`, `0` regressions, `22.7494%` RHAE)** — cracking **`sc25` L3** via Option 3 CPU and **`ar25` L2** via DarkSnail's **first-ever live Gemma-4-31B solve** (`159` VLM calls `-29.3%`, `740.93s` `-28.3%` vs. `v0.3.0`; Goal-DSL `Stiefel-LoRA` `68.3% -> 80.0%`). |

---

## 2. Lean 4 Formal Verification

All mathematical invariants governing Project DarkSnail (`v0.5.0`), its Continuous Dynamical System (CDS) cascade, $\mathrm{SO}(6)$ Kelvin-Mandel stiffness rotors, 3-point discrete Morse + MAD affine-invariant shielding, 3D Ideal MHD / Relaxed-Flow MRxMHD isomorphisms, Kuramoto-Sakaguchi `K = V` frustration shifts, Petri-net P/T-invariants, `FPRM` Banach contraction Cauchy halting, `Drift-JEPA` spherical tangent recovery & Fork-JEPA confound cancellation (Theorem 14), `CVSA`/`CertKV`/`LARK`/mean-pool block-sparse attention bounds, Tiered Cold-KV / `EXPAND=12` / Bit-Plane `Q8_0` exact pruning bounds, and `5-bit (4+1)` Weight-Space / Reversible `p-RoPE` Surgery / `Stiefel-LoRA` invariants are machine-checked in **Lean 4 (`v4.36.0`)** with **zero `sorry` and zero compiler warnings** across **`174` `theorem` declarations** (`3,263` LOC, plus `23` `lemma` declarations): [`formalization/OcclusionTriad.lean`](formalization/OcclusionTriad.lean) (`1,447` LOC, `35` `theorem` + `23` `lemma` declarations), [`formalization/BlockBridge.lean`](formalization/BlockBridge.lean) (`864` LOC, `59` `theorem` declarations), [`formalization/ColdKVBitPlane.lean`](formalization/ColdKVBitPlane.lean) (`558` LOC, `45` `theorem` declarations), and [`formalization/WeightSpaceSurgery.lean`](formalization/WeightSpaceSurgery.lean) (`394` LOC, `35` `theorem` declarations):

| Theorem Family | Formal Statement Summary | Source File | Empirical CUDA `float32` Residual |
| :--- | :--- | :--- | :---: |
| `skew_triad_swap_neg` & `skew_triad_self_zero` | Antisymmetry and vanishing self-interaction: $S(W, i, c_2, c_1) = -S(W, i, c_1, c_2)$ with $S(W, i, c, c) = 0$. | `OcclusionTriad.lean` (`L101–L109`) | `0.000e+00` |
| `occlusion_triad_breaks_symmetric_tie` | On a 2-color collision with equal symmetric readout, the skew-symmetric triad shift satisfies $\ell_{\mathrm{post}}(c_1) - \ell_{\mathrm{post}}(c_2) = 2\beta\alpha(W(i_0, c_2, c_1) - W(i_0, c_1, c_2)) > 0$. | `OcclusionTriad.lean` (`L151–L175`) | `< 1.0e-07` |
| `darksnail_readout_energy_conservation` | Pointwise orthogonality on the canvas logit manifold and Slow-Fast recurrent cascade: $\sum_k v_k B_W(u, v, k) = \langle P z_L, \dot u_L\rangle = 0$. | `OcclusionTriad.lean` (`L186–L192`) | `0.000e+00` ($\le 7.451 \times 10^{-9}$) |
| `darksnail_step0_system1_homotopy` | At zero perturbation $\delta z = \mathbf{0}$, $\ell_{\mathrm{DS}}(\ell_{\mathrm{S1}}, 0, 0, u, v, k) = \ell_{\mathrm{S1}}(k)$ identically (exact System 1 equivalence at Step 0). | `OcclusionTriad.lean` (`L206–L209`) | `0.000e+00` |
| `rope2d_medoid_relative_invariance` & `rope2d_arithmetic_norm_lt` | 2D axial RoPE medoid keys preserve exact relative displacement, whereas 2D arithmetic patch averaging strictly attenuates squared key norms. | `OcclusionTriad.lean` (`L258–L307`) | `< 1.0e-06` |
| `darksnail_multistep_spherical_invariance` & `darksnail_multistep_step0_homotopy` | Across any $T$-step unrolled Slow-Fast cascade ($K \in \lbrace 1, 4, 8, 16 \rbrace$), tangent triad updates + spherical norm retraction preserve $\lVert \tilde v_L^{(T)} \rVert_2^2 = \lVert v_L^{(0)} \rVert_2^2$ and reduce identically to System 1 at `W_rec = 0`. | `OcclusionTriad.lean` (`L409–L473`) | Radial Drift: `0.000e+00`<br>Max Ortho: `7.451e-09` |
| `so6_stiffness_preserves_pos_def`, `so6_stiffness_trace_conservation` & `caliper_morse_rejects_washout_step` | $\mathrm{SO}(6)$ Kelvin-Mandel stiffness rotations preserve positive-definite elastic energy and trace $\mathrm{Tr}(M C M^\top) = \mathrm{Tr}(C)$, while 3-point discrete Morse shielding $\Delta_- v(z)\cdot\Delta_+ v(z) > 0$ rejects monotone ramps and step artifacts. | `OcclusionTriad.lean` (`L560–L704`) | $\mathrm{SO}(6)$ Drift: `<= 1.14e-13`<br>Spike Recovery: `1.0000` |
| `mhd_euler_force_balance_bijection`, `stellarator_parity_breaks_tie_and_conserves_flux` & `mrxmhd_flow_bernoulli_jump_conservation` | Exact bijection between 3D ideal MHD $\mathbf{J} \times \mathbf{B} = \nabla p$ and steady Euler/Beltrami flow, flux-surface tangency ($\mathbf{B}\cdot\nabla\psi = 0$), sub-Alfvénic Beltrami multiplier `mu_tilde = mu / (1 - M^2)`, Bernoulli jump $\lbrack\!\lbrack p + \tfrac{1}{2}(1+M^2)B^2 \rbrack\!\rbrack_{\mathcal I_i} = 0$, and KAM Diophantine gap. | `OcclusionTriad.lean` (`L733–L1020`) | `0.000e+00` |
| `kuramoto_kv_frustration_shift`, `petri_invariant_orthogonality`, `fprm_contraction_cauchy_bound` & `morse_extremum_mad_zscore_invariance` | Kuramoto-Sakaguchi `K = V` frustration decomposition, Petri-net P/T-invariant orthogonality $\langle w, B\sigma \rangle = 0$, `FPRM` Banach contraction Cauchy residual bound $d(z_{k+1}, z^\ast) \le \frac{q}{1-q}\varepsilon_{\mathrm{halt}}$, and 3-point Morse + MAD z-score affine invariance. | `OcclusionTriad.lean` (`L1021–L1384`, Thms 10–13) | `0.000e+00` |
| `spherical_tangent_recovery_orthogonal`, `drift_recovery_step0_homotopy` & `fork_difference_cancels_shared_background` | `Drift-JEPA` spherical tangent projection orthogonality $\langle v, \Pi_{T_v S^{M-1}} d \rangle = 0$, exact $\eta = 0$ retraction homotopy, and Fork-JEPA cloned-state cancellation of any shared additive confound $b(s)$. | `OcclusionTriad.lean` (`L1395–L1445`, Thm 14) | `1.192e-07` (`19,484` live forks)<br>`0.000e+00` (Step-0 & confound) |
| `block_bridge_causal_budget_nonincreasing` & `bridge_aware_residual_zero_overlap` | Measure-preserving donor-recipient block bridge guarantees $\Delta B_{\mathrm{causal}} = k \cdot R_B(L_{\mathrm{tail}} - R_B) \le 0$, `n_b^2` retargeting count invariance, and zero overlap between routed residual branches and Beltrami-shielded blocks. | `BlockBridge.lean` (`L55–L308`, Thms 3.1–3.4) | `0.000e+00` (`float32` prefill) |
| `cvsa_lse_coverage_lower_bound`, `certkv_tail_mean_residual_bound`, `mean_pool_needle_attenuation` & `lark_prune_shield_disjointness` | Closed-loop `CVSA` partition-mass error contraction, `CertKV` weighted tail-mean Cauchy-Schwarz bound, $1 / R_B$ uniform block mean-pooling needle dilution vs. max-scoring, and `LARK` write-set disjointness preserving shielded keys. | `BlockBridge.lean` (`L538–L864`, Thms 3.5a–3.7) | `1.110e-16` (16-pt IG completeness) |
| `bitplane_upper_bound_sound`, `softcap_strict_mono_on_real`, `expand_run_dma_savings` & `cold_kv_gather_exact_parity` | Bit-plane `Q8_0` upper-bound soundness & exact greedy argmax preservation under Gemma 4 `softcap * tanh(z / softcap)` monotonicity, `EXPAND=12` contiguous DMA run coalescing & zero-duplicate cardinality bounds, and read-only `mmap` Cold-KV zero-write exact gather parity. | `ColdKVBitPlane.lean` (`L1–L558`, `45` thms) | `0.000e+00` (`100/100` argmax, `0.0` gather err) |
| `hadamard_preserves_inner_product`, `five_bit_split_exact_reconstruction`, `surgery_apply_revert_exact` & `stiefel_lora_step0_homotopy` | Block-Hadamard inner-product invariance, `5-bit (4+1)` exact reconstruction & residual norm halving, `p-RoPE` `q_nope` isolation, bit-exact reversible surgery, `k_eq_v` guard, and Riemannian `Stiefel-LoRA` Step-0 homotopy. | `WeightSpaceSurgery.lean` (`L1–L394`, `35` thms) | `0.000e+00` (`0.0` revert & Step-0 err,<br>`<= 2.0e-5` Stiefel defect) |

---

## 3. ARC-AGI-1 & ARC-AGI-3 Benchmarks

### 3.1 Empirical Evaluation on ARC-AGI-1 ($N = 400$)

Benchmark results from [`scripts/evaluate_darksnail_arc.py`](scripts/evaluate_darksnail_arc.py) (archived in [`results/darksnail_arc_evaluation_summary.json`](results/darksnail_arc_evaluation_summary.json) and [`results/submission_darksnail_v2.json`](results/submission_darksnail_v2.json); full per-task breakdown in [`docs/EXPERIMENT_RESULTS.md`](docs/EXPERIMENT_RESULTS.md)):

| System Variant | Exact Shapes (`/ 419`) | Fractional Score ($/ 400$) | Accuracy (%) | Wilson 95% CI (%) | Strict All-Pair Tasks Solved | Paired Exact McNemar $p$-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| System 1 Zero-Shot (`submission_s1_zero_shot.json`) | `368 / 419` (`87.83%`) | $0.50$ | $0.125\%$ | $[0.01\%, 1.19\%]$ | $0$ | Baseline |
| `brain-ai` Phase 3 System 2 (`submission_s2_adapted.json`) | `368 / 419` (`87.83%`) | $16.50$ | $4.125\%$ | $[2.57\%, 6.55\%]$ | $15$ | $p = 3.05 \times 10^{-5}$ (vs. S1, $+15 / -0$) |
| Project DarkSnail (`submission_darksnail_v2.json`) | `419 / 419` (`100.00%`) | $\mathbf{38.00}$ | $\mathbf{9.500}\%$ | $[7.00\%, 12.77\%]$ | $\mathbf{38}$ | $p = 2.38 \times 10^{-7}\text{ (vs. S2, }+23 / -0\text{)}$ |

> [!NOTE]
> **Generalization & Zero Task-ID Branching ([`scripts/check_shape_and_pullback_generalization.py`](scripts/check_shape_and_pullback_generalization.py)):** The evaluation pipeline contains zero task-ID branching or per-task specialization across all 400 tasks. The geometric shape rules in `infer_arc_output_shape_beltrami` score `419 / 419` (`100.00%`) in-sample on the evaluation split and `393 / 416` (`94.47%`) out-of-sample on the ARC training split (`results/shape_and_pullback_generalization.json`).

![Project DarkSnail ARC-AGI-1 Showcase Gallery](results/darksnail_v2_showcase_gallery.png)

![Project DarkSnail 201-Channel Continuous Spectral, Multi-Bounce Ray & Jordan Enclosure Basis](results/darksnail_spectral_field_basis.png)

### 3.2 Embodied Interactive Evaluation on ARC-AGI-3 (25 Games, 183 Levels)

Full architectural derivation and per-game telemetry in [`papers/darksnail_gemma4_arc3_preprint.md`](papers/darksnail_gemma4_arc3_preprint.md), [`docs/DARKSNAIL_GEMMA4_31B_ARCHITECTURE.md`](docs/DARKSNAIL_GEMMA4_31B_ARCHITECTURE.md), [`scripts/evaluate_darksnail_arc3.py`](scripts/evaluate_darksnail_arc3.py), [`results/darksnail_v030_arc3_cpu_summary.json`](results/darksnail_v030_arc3_cpu_summary.json), [`results/darksnail_v030_arc3_multimodal_gemma4_summary.json`](results/darksnail_v030_arc3_multimodal_gemma4_summary.json), [`results/darksnail_arc3_evaluation_summary.json`](results/darksnail_arc3_evaluation_summary.json), and [`results/v04_jepa_rtx6000_20261228/four_arm_arc3_ablation_receipt.json`](results/v04_jepa_rtx6000_20261228/four_arm_arc3_ablation_receipt.json).

`DarkSnailArc3Agent` ([`darksnail/arc3.py`](darksnail/arc3.py), [`darksnail/arc3_system2.py`](darksnail/arc3_system2.py)) operates in interactive $64 \times 64$ 16-color POMDP environments (`arc_agi` SDK, 25 games, 183 levels, `1000` action budget/game) with **zero game-ID branching** and **zero inspection of environment source files** (enforced via `ARC3_INTEGRITY_MANIFEST`):

1. **Tri-Channel Temporal Clock-Content Splitting (`TemporalClockContentSplitter`):** Filters monotone HUD countdown bars, $k$-cycle blinkers/patrols, and subframe validation waves ($\mathcal H_{\mathrm{clock}} \oplus \mathcal H_{\mathrm{nope}}$) via action-conditioned MDP homomorphisms so no-op actions map to identical `grid_nope` digests.
2. **Relational Contact-Graph Sheaf (`ContactGraphSheaf`), Unstranded `TropicalStateLatchSheaf`, Petri-Net P/T-Invariants & Elastic-Anvil** $\mathrm{SE}(2) \times \mathrm{FSA}$ **Solvers:** Propagates $\mathrm{SE}(2)$ twists `(v_y, v_x, omega)` in $\mathfrak{se}(2)$ under unilateral non-penetration coboundaries $(\delta\mathbf v)(e) \ge 0$, computes the tropical min-plus Kleene closure $\mathbf C^\ast = \bigoplus_{m=0}^{N-1} \mathbf C^{\otimes m}$ over `91` discovered FSA latch states (`6,983` tropical rules), solves exact $\mathrm{GF}(q)$ row-echelon toggle systems, Tarjan trapped-SCC restarts, topological `beta_1` first-Betti cavity routing, and elastic-anvil Minkowski configuration-space BFS (`_plan_elastic_rect_config_bfs` with border-clipped palette hitboxes).
3. **Online Rank-2** $\mathfrak{so}(16)$ **Cayley Rotors, `FPRM` Cauchy Halting & Selective Multimodal `google/gemma-4-31B-it` System-2 (`Arc3System2Bridge` + `VLJEPACallosalGate`):** Couples `TiK` Koopman rollouts and `SphericalForkJEPASidecar` $\mathfrak{so}(16)$ Cayley rotors with `256x256` `SARBLOH` annotated Blueprints, `OPINE` + `VL-JEPA` selective wake triggers, pinned Stage B1 `Stiefel-LoRA`, and 100%-retrodiction-verified DSL hypothesis synthesis.

| Agent Configuration | Levels Solved ($/ 183$) | Level Solve Rate | Games with $\ge 1$ Level Solved ($/ 25$) | Full Games Won ($/ 25$) | Mean Levels / Game | Official RHAE Score (%) | Net Delta vs. `v0.2.0` (`63 / 183`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unshielded Greedy Ablation (no $\mathcal H_{\mathrm{clock}} \oplus \mathcal H_{\mathrm{nope}}$) | `1 / 183` | `0.55%` | `1 / 25` (`4.0%`) | `0 / 25` (`0.0%`) | `0.04` | `0.0002%` | — |
| Random Legal Baseline (`ARC3RandomBaselineAgent`) | `2 / 183` | `1.09%` | `2 / 25` (`8.0%`) | `0 / 25` (`0.0%`) | `0.08` | `0.0013%` | Baseline ($p = 1.94 \times 10^{-5}$) |
| `v0.2.0` `DarkSnailArc3Agent` (Offline CPU / Callosal GPU) | `63 / 183` | `34.43%` | `25 / 25` (`100.0%`) | `4 / 25` (`16.0%`: `sb26, cn04, tr87, sk48`) | `2.52` | `19.9237%` | Baseline |
| `v0.3.0` `DarkSnailArc3Agent` (`symbolic_offline`, `545.7s` Colab CPU) | `67 / 183` | `36.61%` | `25 / 25` (`100.0%`) | `5 / 25` (`20.0%`: `+re86` `8/8`) | `2.68` | `22.5867%` | `+4 / -0` levels, `+1` win, `+2.6631 pp` (`+13.37%` rel) RHAE |
| `v0.3.0` Live Multimodal `google/gemma-4-31B-it` (`f0b293d`, `3471.1s`) | `65 / 183` | `35.52%` | `24 / 25` (`96.0%`) | `5 / 25` (`20.0%`: `+re86` `8/8`) | `2.60` | `22.5812%` | `+2` levels vs. `v0.2.0`; `-25` resets on `ls20/bp35/tu93`, `-2` on `g50t/sc25` |
| `v0.3.0` RTX PRO 6000 Upgraded CPU Symbolic (`darksnail_v030_rtx6000_arc3_cpu_summary.json`) | `69 / 183` | `37.70%` | `25 / 25` (`100.0%`) | `5 / 25` (`20.0%`: `cn04, re86, sb26, sk48, tr87`) | `2.76` | `22.7440%` | `+6 / -0` levels (`ka59 5/7`), `+1` win, `+2.8204 pp` (`+14.16%` rel) RHAE |
| `v0.3.0` RTX PRO 6000 Live Multimodal `gemma-4-31B-it` (`225` VLM Calls, `1,033.45s`) | `69 / 183` | `37.70%` | `25 / 25` (`100.0%`) | `5 / 25` (`20.0%`: `cn04, re86, sb26, sk48, tr87`) | `2.76` | `22.7440%` | `+6 / -0` vs. `v0.2.0`, `0` regressions (`25/25` ties vs. CPU, `400` resets) |
| `v0.4.0` RTX PRO 6000 Full JEPA + Selective `VL-JEPA` Gate (`144` VLM Calls, `814.78s`) | `69 / 183` | `37.70%` | `25 / 25` (`100.0%`) | `5 / 25` (`20.0%`: `cn04, re86, sb26, sk48, tr87`) | `2.76` | `22.7440%` | `-36.0%` VLM calls (`225 -> 144`), `-21.2%` wall time vs. `v0.3.0`, `0` regressions |
| `v0.5.0` RTX PRO 6000 Option 3 CPU Stall-Activated Goal Solver (`388.10s`) | `70 / 183` | `38.25%` | `25 / 25` (`100.0%`) | `5 / 25` (`20.0%`: `cn04, re86, sb26, sk48, tr87`) | `2.80` | `22.7485%` | `+7 / -0` vs. `v0.2.0` (`+1` net solve: `sc25` `2/6 -> 3/6`, `0` regressions) |
| **`v0.5.0` RTX PRO 6000 Full Opt3+Opt4 + Goal-DSL `Stiefel-LoRA` (`159` VLM Calls, `740.93s`)** | **`71 / 183`** | **`38.80%`** | **`25 / 25` (`100.0%`)** | **`5 / 25` (`20.0%`: `cn04, re86, sb26, sk48, tr87`)** | **`2.84`** | **`22.7494%`** | **`+8 / -0` vs. `v0.2.0` (`+sc25` L3, `+ar25` L2 live VLM solve), `-29.3%` VLM calls, `-28.3%` wall time, `0` regressions** |

Complete game victories are achieved on **`sb26` (`8/8` levels in `124` actions, `0` resets)**, **`cn04` (`6/6` in `186` actions, `0` resets)**, **`tr87` (`6/6` in `216` actions, `0` resets)**, **`sk48` (`8/8` in `498` actions, `0` resets)**, and **`re86` (`8/8` in `611` actions, `0` resets)**, alongside **`ka59` (`5/7` levels, `20.50%` RHAE, `5` resets)**, **`wa30` (`5/9`, `27.75%` RHAE)**, **`sc25` (`3/6`, L3@787)**, `tu93` (`3/9`, L3@494), **`ar25` (`2/8`, L2 via live Gemma-4 `@goal_*`)**, `vc33` (`2/7`), and `cd82` (`2/6`).

![Project DarkSnail ARC-AGI-3 Diagnostics](results/darksnail_arc3_diagnostics.png)

---

## 4. DarkSnail v0.4 JEPA & v0.5 Stall-Activated Goal Solver

### 4.1 DarkSnail `v0.5.0` Stall-Activated Goal Solver & Executable `@goal_*` VLM DSL (`71 / 183`, `22.7494%` RHAE)

Full specification, Mermaid diagram, per-family `@goal_*` breakdown, and SHA-256 provenance in [`docs/DARKSNAIL_V05_STALL_GOAL_SOLVER.md`](docs/DARKSNAIL_V05_STALL_GOAL_SOLVER.md); verified Cloud Run RTX PRO 6000 Stage 2 receipts in [`results/v05_goal_solver_rtx6000_20261228/`](results/v05_goal_solver_rtx6000_20261228/) and pinned Goal-DSL `Stiefel-LoRA` (`18.60 MiB`) in [`checkpoints/goal_dsl_v05/`](checkpoints/goal_dsl_v05/).

- **Option 3 (`darksnail/goal_distiller_v5.py`):** Zero-regression stall-activated fallback (`v05_stall_step_threshold = 240`, `v05_stall_reset_threshold = 6`) combining `CrossLevelRelationalGoalDistiller`, `CrossResetPrefixTabu` (backward dead-basin closure), `ActionEquivalencePruner` (`D4` orbit dedup), and `StallGuidedBeamPlanner` — cracking **`sc25` L3 (`2/6 -> 3/6`, L2 accelerated `517 -> 400`, L3@787)** on CPU (`0` VLM calls).
- **Option 4 (`darksnail/arc3_system2.py` + `v0.5` Goal-DSL `Stiefel-LoRA`):** Synthesizes 6 verifiable executable `@goal_*` distance predicates (`@goal_clear`, `@goal_contact`, `@goal_match_color_count`, `@goal_merge`, `@goal_align_bbox`, `@goal_sequence`) compiled directly into `StallGuidedBeamPlanner` (`verify_goal_predicate` + `compile_executable_goal_heuristic`). In-notebook 30-step `Stiefel-LoRA` (`0/30` rollbacks, `peak_vram_gib = 60.83 / 96 GiB`, `use_cache_restored = true`) lifts held-out 6-family clean pass **`68.3% -> 80.0%` (`+11.7 pp`)** and cracks **`ar25` L2 (`1/8 -> 2/8`)** — DarkSnail's **first-ever live Gemma-4-31B ARC-AGI-3 solve** — with `25%` fewer VLM calls (`9` vs. `12`) and the highest Official RHAE (`22.7494%`).

| Stage 2 Paired 4-Arm Ladder (`ARC3_SEED = 0`, RTX PRO 6000, `0 B` Tmpfs GCS Stream) | Levels Solved (`/ 183`) | Full Wins (`/ 25`) | Official RHAE (%) | VLM Calls | Peak Verified `@goal_*` (End) | Live JEPA Drift | Wall Time (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm_a_v04_cpu_baseline` (`v0.4` CPU Baseline) | `69 / 183` (`37.70%`) | `5 / 25` | `22.7440%` | `0` | `0` (`0`) | — | `237.17` |
| `arm_b_v05_option3_cpu` (`v0.5` Option 3 CPU) | `70 / 183` (`38.25%`, `+1`) | `5 / 25` | `22.7485%` | `0` | `0` (`0`) | — | `388.10` |
| `arm_c_v05_zeroshot_vlm_goal_dsl` (`v0.5` Opt3+Opt4 Zero-Shot Gemma-4) | `71 / 183` (`38.80%`, `+2`) | `5 / 25` | `22.7488%` | `161` | `15` / `12` games (`6`) | `1.192e-7` (`19,375` forks) | `728.90` |
| **`arm_d_v05_goal_lora_full` (`v0.5` Full + Goal-DSL `Stiefel-LoRA`)** | **`71 / 183` (`38.80%`, `+2`)** | **`5 / 25`** | **`22.7494%`** | **`159` (`-29.3%`)** | **`12` / `12` games (`4`)** | **`1.192e-7` (`19,368` forks)** | **`740.93` (`-28.3%` vs. `v0.3.0`)** |

![DarkSnail v0.5 Stall-Activated Goal Solver 4-Arm Diagnostics](results/v05_goal_solver_rtx6000_20261228/v05_goal_solver_diagnostics.png)

### 4.2 DarkSnail `v0.4.0` JEPA Cross-Pollination (`-36.0%` VLM Calls, `1.000` AUROC, `1.192e-7` Drift)

Full specification, Mermaid architecture diagram, honest scientific discussion, and SHA-256 provenance in [`docs/DARKSNAIL_V04_JEPA_CROSS_POLLINATION.md`](docs/DARKSNAIL_V04_JEPA_CROSS_POLLINATION.md); verified Cloud Run RTX PRO 6000 Stage 4 receipts in [`results/v04_jepa_rtx6000_20261228/`](results/v04_jepa_rtx6000_20261228/) and pinned delta checkpoints (`20.22 MiB` total) in [`checkpoints/jepa_v04/`](checkpoints/jepa_v04/).

DarkSnail `v0.4.0` couples four JEPA pillars onto `google/gemma-4-31B-it` + Stage B1 `Stiefel-LoRA` via [`darksnail/jepa_sidecar.py`](darksnail/jepa_sidecar.py) and [`darksnail/arc3_system2.py`](darksnail/arc3_system2.py):

1. **`VL-JEPA` Selective Callosal Decoding + 1-Prefill Fix:** `VLJEPACallosalGate` (`99,073` params, `388.0 KiB`) distills Layer-29 `Gemma4BeltramiCallosalShell` rule shifts (`1,024` train / `128` val synthetic POMDP episodes, **`1.0000` held-out AUROC, `0.0000` FA rate, `tau_wake = 0.58905`, p95 `drift_risk_threshold = 0.89711`**) and combines with the `Arc3System2Bridge` 1-prefill fix (`skip_unused_prefill = True`) and hardened `compile_retrodiction_guidance`.
2. **`SphericalForkJEPASidecar` + `LeWM` `SIGReg`:** Closed-form Woodbury $\mathfrak{so}(16)$ Cayley slot-rotors with 1-step quadratic Newton polish (`5,100,434`-param wide backbone trained `16` epochs on `8,192` cloned-state forks with `CosineAnnealingLR` + best-epoch restore: `0.5611 -> 0.4673`, `val_mean_fork_diff_l2 = 0.0995`, **`max_radial_drift = 1.192e-7`** across `19,484` live forks) regularized by isotropic characteristic-function `SIGReg`.
3. **`Slow SVReg` + `Causal-JEPA` Object-Slot Masking:** Identity-biased gated residuals (`c_0 = 0.1`) with sliced variance floor + slowness regularization and masked slot prediction exposing a sparse $K_{\mathrm{slots}} \times K_{\mathrm{slots}}$ `causal_influence_matrix`.
4. **`Drift-JEPA` Geodesic Recovery + Split-Conformal `Wagner`:** Rank-2 tangent recovery on $T_v S^{15}$ (`OcclusionTriad.lean` Theorem 14) paired with split-conformal calibration (`calibration_mode = "conformal_split"` in [`darksnail/longbench.py`](darksnail/longbench.py)).

| Stage 4 Paired 4-Arm Ablation (`ARC3_SEED = 0`, RTX PRO 6000, `0 B` Tmpfs GCS Stream) | Levels Solved (`/ 183`) | Full Wins (`/ 25`) | Official RHAE (%) | VLM Calls | Verified / Total DSL | Live JEPA Drift | Wall Time (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm_a_cpu_v030` (CPU Symbolic `v0.3.0`) | `69 / 183` (`37.70%`) | `5 / 25` | `22.7440%` | `0` | `0 / 0` (`0.0%`) | — | `232.16` |
| `arm_b_phase0_stiefel_lora` (Gemma-4 + Stage B1 + 1-Prefill) | `69 / 183` (`37.70%`) | `5 / 25` | `22.7440%` | `225` | `31 / 158` (`19.62%`) | — | `960.28` |
| `arm_c_cpu_online_fork_jepa` (CPU + `18.8K` Online Fork-JEPA) | `69 / 183` (`37.70%`) | `5 / 25` | `22.7440%` | `0` | `0 / 0` (`0.0%`) | `1.192e-7` (`19,495` forks) | `288.36` |
| **`arm_d_full_v04` (Full `v0.4.0`: Wide Fork-JEPA + `VL-JEPA` Gate)** | **`69 / 183` (`37.70%`)** | **`5 / 25`** | **`22.7440%`** | **`144` (`-36.0%`)** | **`13 / 103` (`12.62%`)** | **`1.192e-7` (`19,484` forks)** | **`814.78` (`-15.2%` vs. B / `-21.2%` vs. `v0.3.0`)** |

![DarkSnail v0.4 JEPA 4-Arm Ablation Diagnostics](results/v04_jepa_rtx6000_20261228/v04_jepa_ablation_diagnostics.png)

---

## 5. Long-Context Sparse Attention, Cold-KV & Weight-Space Surgery

### 5.1 `v0.3.0` Physical `block_sparse` + KV-Grouped `v5` `Stiefel-AdamW` + `SAS` Evaluation on `google/gemma-4-31B-it` (`bfloat16`)

Archived in [`results/darksnail_v030_banal_niah_summary.json`](results/darksnail_v030_banal_niah_summary.json) and [`results/darksnail_v030_qasper_modern10k_summary.json`](results/darksnail_v030_qasper_modern10k_summary.json) (live A100-80GB `bfloat16` evaluation under physical `attention_backend="block_sparse"` with the **30 MB** KV-grouped binary `D-LSA` sidecar `gemma4_31b_router_v5_dec2026.safetensors` — `2.7x` smaller than the `82 MB` `v4` sidecar, calibrated strictly on held-out `allenai/qasper:train` in `155.1s` via `bridge_aware=True` + `Stiefel-AdamW` + `SAS` + multi-depth `r = 2..5` + 16-pt Integrated Gradients Blind-Head 4-bit Max-Scoring [`completeness_error = 1.110e-16`, `oracle_gain = 0.22364`]):

#### `v0.3.0` 50-Position Banal NIAH (`'spherical coordinates'`, $N = 4,096$, Physical `block_sparse`)

| Tree Depth $r$ | Measured Budget | `window@r` Recall | `v4_triad@r` Recall (`v0.2.0` $\to$ `v0.3.0`) | `darksnail@r` Recall [Wilson 95% CI] | $\Delta\text{Recall}$ vs. `v0.2.0` (`darksnail@r`) | Prefill Speedup (`pre-opt` $\to$ `f0b293d`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $r = 0$ (`dense`) | $100.0\%$ | — | $100.0\%$ ($50/50$) | $\mathbf{100.0}\%\ [92.87\%, 100.0\%]$ ($50/50$) | $0.0\%$ | $1.00\times$ (`1835.5 ms`) |
| $r = 2$ | $89.6\%$ | $72.0\%$ ($36/50$) | $92.0\% \to \mathbf{100.0}\%$ ($50/50$) | $\mathbf{100.0}\%\ [92.87\%, 100.0\%]$ ($50/50$) | $+0.0\%$ | $0.20\times \to 0.39\times$ |
| $r = 3$ | $85.5\%$ | $68.0\%$ ($34/50$) | $42.0\% \to \mathbf{100.0}\%$ ($50/50$) | $\mathbf{100.0}\%\ [92.87\%, 100.0\%]$ ($50/50$) | $+\mathbf{6.0}\%$ (vs. $94.0\%$) | $0.20\times \to 0.40\times$ |
| $r = 4$ | $81.7\%$ | $60.0\%$ ($30/50$) | $16.0\% \to \mathbf{98.0}\%$ ($49/50$) | $\mathbf{100.0}\%\ [92.87\%, 100.0\%]$ ($50/50$) | $+\mathbf{16.0}\%$ (vs. $84.0\%$) | $0.20\times \to 0.41\times$ |
| $r = 5$ | $81.7\%$ | $60.0\%$ ($30/50$) | $6.0\% \to \mathbf{98.0}\%$ ($49/50$) | $\mathbf{100.0}\%\ [92.87\%, 100.0\%]$ ($50/50$) | $+\mathbf{32.0}\%$ (vs. $68.0\%$) | $0.20\times \to 0.41\times$ |

#### `v0.3.0` LongBench QASPER ($n = 200$, Physical `block_sparse`: Legacy `6K` & Extended `10K` Ablations)

| QASPER Track (`n = 200`, `google/gemma-4-31B-it` `bfloat16`) | Truncated Papers | `dense` F1 | `window@5` F1 | `v4_triad@5` F1 [Budget] | `darksnail@5` F1 [Budget] | Key Empirical Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Legacy `6K` (`max_ctx=6000`, `prompt_style="legacy"`)** | $45 / 200$ | $49.60$ | $33.40$ | $43.90$ (`+14.05` vs. `v0.2.0` $29.85$) | $\mathbf{49.40}$ (`99.6%` of dense, `+5.50` vs. `v4@5`) | Full depth sweep (`r=2..5`): `darksnail@r = 48.4 / 49.0 / 49.4 / 49.4` vs. `v4_triad@r = 47.2 / 44.3 / 43.9 / 43.9`. |
| **Modern `10K` Clean (`max_ctx=10240`, `symmetric`, no probe)** | $\mathbf{7 / 200}$ | $46.20$ | — | $41.59\ [67.41\%]$ | $\mathbf{44.66}\ [67.36\%]$ (`+3.07` vs. `v4@5`, $p=0.31$ vs. dense) | Cuts truncation $45 \to 7$ and cures `zeno_flux` saturation ($1.0000 \to 0.1505$); `symmetric` prompt costs $-3.40$ F1 vs. concise `legacy`. |
| **Modern `10K` + Uncalibrated `Wagner` Probe (`t = 0.50`)** | $\mathbf{7 / 200}$ | $45.32$ | — | $41.50\ [67.41\%]$ | $\mathbf{44.61}\ [67.36\%]$ (`+3.11` vs. `v4@5`, $p=0.63$ vs. dense) | Layer-29 `WagnerAnswerabilityProbe` reaches **`0.9829` AUROC** on `n=48` held-out `train`, but uncalibrated `t=0.5` adds `+19` false abstentions (`28 -> 47`), costing $-0.88$ F1. |
| **Live RTX PRO 6000 Legacy `6K` (`v5` `block_sparse`, `sm_120`)** | $45 / 200$ | $49.74$ | $35.30$ | $43.67\ [65.9\%]$ | $\mathbf{47.38}\ [65.9\%]$ (`95.3%` of dense, `+12.08` vs. `window@5`) | Independent Blackwell RTX PRO 6000 (`94.97 GiB`, `torch 2.11+cu128`, `transformers 5.27.1`) replication: `100.0%` (`50/50`) Banal NIAH at all $r \in \lbrace 2,3,4,5 \rbrace$ (`80.9%` budget); `64` live Frozen-KV traces (`0.9825` prefill / `0.9891` tail / `0.9668` decode cosine; [`results/darksnail_v030_rtx6000_qasper_legacy6k_summary.json`](results/darksnail_v030_rtx6000_qasper_legacy6k_summary.json)). |
| **Live RTX PRO 6000 Modern `10K` + Matched-Template `Wagner` (`n=96`, `l2=10`, `t=0.4324`)** | $\mathbf{7 / 200}$ | $\mathbf{50.96}$ | — | $39.52\ [66.43\%]$ | $\mathbf{47.23}\ [66.21\%]$ (**`+7.71`** vs. `v4@5`, $p=0.0002$) | Matching Wagner's training template (`legacy`) + stronger `l2_reg=10.0` achieves `1.00` train AUROC (`0.0%` false abstention), lifts dense to an all-time high `50.96` F1 (`zeno_flux = 0.1521`), and beats `v4_triad@5` by `+7.72` `[+3.28, +12.25]` (`54W/27L/119T`; [`results/darksnail_v030_rtx6000_qasper_modern10k_summary.json`](results/darksnail_v030_rtx6000_qasper_modern10k_summary.json)). |

![Live RTX PRO 6000 Track A NIAH, QASPER & Frozen-KV Fidelity](results/track_a_rtx6000_dec2026_curves.png)

### 5.2 Live RTX PRO 6000 (`94.97 GiB` Blackwell) Ultra-Long-Context Suite: Tiered Cold-KV (`64K–256K`), Bit-Plane `Q8_0` LM Head & `32K` Fable Two-Hop

Verified live on **`NVIDIA RTX PRO 6000 Blackwell Server Edition`** (`torch 2.11.0+cu128`, `transformers 5.27.1`, native `bfloat16` `google/gemma-4-31B-it` mounted read-only via GCS FUSE) via [`notebooks/darksnail_longctx_hyperopt_colab.ipynb`](notebooks/darksnail_longctx_hyperopt_colab.ipynb) and archived in [`results/cold_kv_64k_256k_receipt.json`](results/cold_kv_64k_256k_receipt.json), [`results/bitplane_lmhead_receipt.json`](results/bitplane_lmhead_receipt.json), and [`results/fable_twohop_eval_receipt.json`](results/fable_twohop_eval_receipt.json):

- **Tiered Cold-KV Cache + `EXPAND=12` + Morse-MAD Coalescing (`darksnail/cold_kv.py`, `darksnail/window_expand.py`):**
  - `16K` bit-exact parity across all `10` Global `bfloat16` layers: `ram_gather_max_err = 0.0`, `mmap_gather_max_err = 0.0`, `mmap_ssd_bytes_written = 0`, `mmap_sha256_unchanged = true`.
  - Scaling `64K -> 256K` (`k = 256` active blocks, `VRAM -> Pinned RAM -> Read-Only mmap`):

| Context Length | Vanilla `Top-K` p50 (`ms`) | `EXPAND=12` + Morse p50 (`ms`) | Speedup | Hit Rate (`Vanilla -> EXPAND+Morse`) | PCIe Traffic (`Vanilla -> EXPAND+Morse`) | Evictions | Contiguous Burst / DMA Reduction |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64K` | `0.413` | **`0.321`** | **`1.29x`** | `81.35% -> 93.29%` | `286.5 MB -> 103.0 MB` (**`2.78x`** less) | `573 -> 206` | `8.03x` burst / `3.49x` DMA |
| `128K` | `0.440` | **`0.361`** | **`1.22x`** | `79.26% -> 87.70%` | `318.5 MB -> 189.0 MB` (**`1.69x`** less) | `637 -> 378` | `8.00x` burst / `4.85x` DMA |
| `256K` | `0.487` | **`0.279`** | **`1.75x`** | `72.92% -> 93.98%` | `416.0 MB -> 92.5 MB` (**`4.50x`** less) | `832 -> 185` | `8.00x` burst / `4.41x` DMA (`0 B` SSD writes) |

![Tiered Cold-KV Decode Latency and DMA Coalescing on RTX PRO 6000](results/cold_kv_latency_and_coalescing.png)

- **Exact 2-Stage Bit-Plane `Q8_0` LM Head (`darksnail/bitplane_lmhead.py`, `darksnail/weight_space.py`):**
  - Initial Wave-1 `4-bit` prototype achieved **`100 / 100` (`100.0%`) bit-exact greedy argmax parity** and **`100 / 100` softcap monotonicity**, but stalled at `28.16%` prune (`49.076 ms` p50 vs. `1.915 ms` dense `bf16`).
  - **Wave-2 / Pillar 4 Breakthrough (`5-bit 4+1` Fused Triton Kernels + Zero-Loop GPU `argmax_exact`):** Halving the lower-plane residual norm lifts `B = 1` pruning to **`99.97%–99.98%` (`42–87` survivors out of `262,144`)**, cutting `B = 1` latency **`38.2x`** to **`1.286 ms` (`1.484x` faster than NVIDIA cuBLAS `bf16`, `777.5 tok/s`, `0 B` transform)** unrotated, or **`1.528 ms` (`1.249x`, `100/100` exact `Q8` & `FP32` parity)** with the `8.21 MiB` Block-Hadamard + `PCA-8` sidecar ([`results/ws_surgery_pillar4_overnight_20261221/weight_space_lmhead_receipt.json`](results/ws_surgery_pillar4_overnight_20261221/weight_space_lmhead_receipt.json)).

![Bit-Plane Q8_0 LM Head Stage-1 Pruning and Latency on Gemma 4 31B](results/bitplane_lmhead_pruning_and_latency.png)

- **Fable `32K` High-Entropy Two-Hop Evaluation (`darksnail/fable_eval.py`):**
  - `32,780`-token code archive (`244` unique blocks, `6.36 bits` Shannon entropy; `Fact A = ROOK-2214-DELTA` by `Dr. Imura` at `5.0%` depth, `Decoy 1` at `33.1%`, `Decoy 2` at `66.0%`, `Fact B = HERON-0455-KILO` at `94.1%`):
  - **Offline `4,096`-block routing ablation (`k = 256`, `12` trials):** `vanilla` (`0.00` Fact A / `1.00` Fact B -> `FAIL_RECENCY`) and `expand` (`0.00` Fact A / `1.00` Fact B -> `FAIL_RECENCY`) both fail early-depth recall, while **`morse_mad` achieves `1.00` Fact A / `1.00` Fact B / `1.00` Two-Hop (`0.00` decoy capture, `0.186 ms` p50 -> `CLEAN_PASS`)**.
  - **Live `google/gemma-4-31B-it` `34,816`-token generation (RTX PRO 6000 `bfloat16`, chunked SDPA prefill):** **`CLEAN_PASS` (rung 5/5)** — exact verbatim `ROOK-2214-DELTA`, `Dr. Imura`, and `HERON-0455-KILO` with zero decoys, zero author bleed, and zero confabulation at `118.26 ms` p50 (`8.45 tok/s` steady).

![Fable 32K High-Entropy Two-Hop Retrieval and Routing Latency](results/fable_twohop_eval.png)

### 5.3 Weight-Space Programming, Reversible `p-RoPE` Surgery & Automated `Stiefel-LoRA` (Pillar 4 Overnight Suite)

Full technical report in [`docs/WEIGHT_SPACE_SURGERY_AND_STIEFEL_LORA.md`](docs/WEIGHT_SPACE_SURGERY_AND_STIEFEL_LORA.md); verified receipts in [`results/ws_surgery_pillar4_overnight_20261221/`](results/ws_surgery_pillar4_overnight_20261221/) and pinned delta-only sidecars (`45.43 MiB` total across `4` files) in [`checkpoints/weight_space_surgery/`](checkpoints/weight_space_surgery/):

| Track / Experiment (`google/gemma-4-31B-it`, `bfloat16`, Blackwell RTX PRO 6000) | Baseline | DarkSnail Result | Verified Receipt |
| :--- | :---: | :---: | :--- |
| **Track 1 — `5-bit (4+1)` Unrotated LM Head (`B = 1`, `0 B` transform)** | `1.909 ms` (`bf16` cuBLAS) | **`1.286 ms` (`1.484x`, `777.5 tok/s`, `99.97%` prune)** | [`weight_space_lmhead_receipt.json`](results/ws_surgery_pillar4_overnight_20261221/weight_space_lmhead_receipt.json) |
| **Track 1 — `5-bit (4+1)` Rotated LM Head (`B = 1`, `8.21 MiB` sidecar)** | `1.909 ms` (`bf16` cuBLAS) | **`1.528 ms` (`1.249x`, `42` surv, `100/100` `Q8` & `FP32` parity)** | [`weight_space_lmhead_receipt.json`](results/ws_surgery_pillar4_overnight_20261221/weight_space_lmhead_receipt.json) |
| **Track 3 / Loop B — Verifier-Gated `Stiefel-LoRA` + Shared-Prefix APEX (`n = 100` Val)** | `49.0%` (`[39.4%, 58.7%]`) | **`91.0%` pinned B1 64-step (`+42.0 pp`, `[83.8%, 95.2%]`) / `90.0%` pinned B2 80-step (`+41.0 pp`, `[82.6%, 94.5%]`, `0/80` rollbacks)** | [`loopb_overnight_receipt.json`](results/ws_surgery_pillar4_overnight_20261221/loopb_overnight_receipt.json) |
| **Track 2 & Loop A — Shielded `block_sparse` `r = 5` QASPER (`n = 200`, `legacy 6K`)** | `39.91%` (unshielded) / `50.00%` (dense) | **`46.28%` shielded base (`+6.38 pp`)**; Loop A `L35..59` parity (`46.05%`, `p = 0.57`, `max grad <= 1.91`); Surgery `45.44%` (`0.0` revert) | [`qasper_n200_shielded_darksnail_ablation_receipt.json`](results/ws_surgery_pillar4_overnight_20261221/qasper_n200_shielded_darksnail_ablation_receipt.json) |

### 5.4 `v0.2.0` Baseline Archive (`gemma4_31b_router_v4.safetensors`), Llama-3.1-8B Reference & Verified Block-Sparse Kernel

Evaluating `google/gemma-4-31B-it` (`bfloat16`, $L=60$ heterogeneous `5:1` Local/Global layers) with the 10 Global Full-Attention layers (`[5, 11, 17, 23, 29, 35, 41, 47, 53, 59]`) patched with [`SurgicalGemma4Attention`](darksnail/gemma4.py) under the `85.38 MB` `v4` sidecar ([`gemma4_31b_router_v4.safetensors`](checkpoints/router_sidecars/gemma4_31b_router_v4.safetensors); full baseline outputs preserved in [`results/darksnail_longbench_summary.json`](results/darksnail_longbench_summary.json) and [`results/darksnail_bridge_aware_r5_summary.json`](results/darksnail_bridge_aware_r5_summary.json)):

#### LongBench QASPER Scientific Paper QA ($n = 200$, `max_ctx = 6000`)

| Tree Depth $r$ | Sliding Window (`window@r`) F1 [Budget] | Standalone `V4 Triad` (`v4_triad@r`) F1 [Budget] | Project DarkSnail (`darksnail@r`) F1 [Budget] | Paired $\Delta\text{F1}$ vs. `v4_triad@r` [95% CI] ($p$-value, W/L/T) | Paired $\Delta\text{F1}$ vs. `window@r` [95% CI] ($p$-value) | Paired $\Delta\text{F1}$ vs. `dense` ($49.92$) [95% CI] |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $r = 0$ (`dense`) | — | $49.92\ [100.00\%]$ | $49.92\ [100.00\%]$ | — | — | $0.00$ |
| $r = 2$ | $41.75\ [84.51\%]$ | $47.80\ [84.50\%]$ | $\mathbf{50.60}\ [84.50\%]$ | $+2.79\ [+1.27, +4.39]\ (p = 0.0004,\ 59 / 42 / 99)$ | $+8.85\ [+5.10, +12.76]\ (p = 0.0001)$ | $+0.67\ [-0.95, +2.32]$ |
| $r = 3$ | $37.73\ [71.25\%]$ | $42.51\ [71.23\%]$ | $\mathbf{49.95}\ [71.23\%]$ | $+7.44\ [+3.80, +11.03]\ (p = 0.0002,\ 86 / 40 / 74)$ | $+12.22\ [+7.58, +16.94]\ (p = 0.0001)$ | $+0.02\ [-1.57, +1.76]$ |
| $r = 4$ | $33.88\ [60.87\%]$ | $35.91\ [60.85\%]$ | $\mathbf{49.78}\ [60.86\%]$ | $+13.88\ [+9.81, +17.85]\ (p = 0.0001,\ 99 / 34 / 67)$ | $+15.90\ [+10.87, +20.84]\ (p = 0.0001)$ | $-0.14\ [-1.46, +1.19]$ |
| $r = 5$ | $28.34\ [50.15\%]$ | $29.85\ [50.13\%]$ | $\mathbf{49.27}\ [50.14\%]$ | $+19.43\ [+14.67, +24.17]\ (p = 0.0001,\ 118 / 22 / 60)$ | $+20.94\ [+15.56, +26.32]\ (p = 0.0001)$ | $-0.65\ [-3.16, +1.86]$ |

#### Banal NIAH (`'spherical coordinates'`, $N = 4,096$, $50$ Uniform Needle Positions)

| Tree Depth $r$ | Measured Causal Budget | `window@r` Recall [Wilson 95% CI] | `v4_triad@r` Recall [Wilson 95% CI] | `darksnail@r` Recall [Wilson 95% CI] | $\Delta\text{Recall}$ vs. `v4_triad@r` | Exact McNemar $p$-value (Wins / Losses) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $r = 2$ | $82.5\%$ ($1,689.9$ keys) | $62.0\%\ [48.15\%, 74.14\%]$ ($31/50$) | $92.0\%\ [81.16\%, 96.85\%]$ ($46/50$) | $\mathbf{100.0}\%\ [92.87\%, 100.0\%]$ ($\mathbf{50}/\mathbf{50}$) | $+\mathbf{8.0}\%$ | $p = 0.1250\ (+4 / -0)$ |
| $r = 3$ | $70.2\%$ ($1,438.0$ keys) | $46.0\%\ [32.98\%, 59.60\%]$ ($23/50$) | $42.0\%\ [29.38\%, 55.77\%]$ ($21/50$) | $\mathbf{94.0}\%\ [83.78\%, 97.94\%]$ ($\mathbf{47}/\mathbf{50}$) | $+\mathbf{52.0}\%$ | $p < 10^{-6}\ (+26 / -0)$ |
| $r = 4$ | $59.9\%$ ($1,227.1$ keys) | $32.0\%\ [20.76\%, 45.81\%]$ ($16/50$) | $16.0\%\ [8.34\%, 28.51\%]$ ($8/50$) | $\mathbf{84.0}\%\ [71.49\%, 91.66\%]$ ($\mathbf{42}/\mathbf{50}$) | $+\mathbf{68.0}\%$ | $p < 10^{-9}\ (+34 / -0)$ |
| $r = 5$ | $52.3\%$ ($1,071.4$ keys) | $24.0\%\ [14.29\%, 37.41\%]$ ($12/50$) | $6.0\%\ [2.06\%, 16.22\%]$ ($3/50$) | $\mathbf{68.0}\%\ [54.19\%, 79.24\%]$ ($\mathbf{34}/\mathbf{50}$) | $+\mathbf{62.0}\%$ | $p < 10^{-8}\ (+31 / -0)$ |

![Project DarkSnail LongBench QASPER & Banal NIAH Curves](results/darksnail_longbench_curves.png)

#### Cross-Backbone Reference: `Meta-Llama-3.1-8B-Instruct` ($n = 200$ LongBench QASPER)

Archived in [`results/baselines/llama31_8b_darksnail_longbench_summary.json`](results/baselines/llama31_8b_darksnail_longbench_summary.json) (`llama31_8b_router_v3.safetensors`):

| Tree Depth $r$ | Sliding Window (`window@r`) F1 [Budget] | Standalone `Llama Surgery` (`v4_triad@r`) F1 [Budget] | Project DarkSnail (`darksnail@r`) F1 [Budget] | Paired $\Delta\text{F1}$ vs. `v4_triad@r` [95% CI] (W/L) | Paired $\Delta\text{F1}$ vs. `window@r` [95% CI] | Paired $\Delta\text{F1}$ vs. `dense` ($43.10$) [95% CI] |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $r = 0$ (`dense`) | — | $43.10\ [100.00\%]$ | $43.10\ [100.00\%]$ | — | — | $0.00$ |
| $r = 2$ | $34.41\ [78.01\%]$ | $37.70\ [77.99\%]$ | $\mathbf{44.20}\ [77.94\%]$ | $+6.50\ [+2.86, +10.29]\ (83 / 49)$ | $+9.79\ [+4.87, +14.78]$ | $+1.10\ [-1.23, +3.63]$ |
| $r = 3$ | $29.99\ [66.93\%]$ | $35.92\ [66.91\%]$ | $\mathbf{43.33}\ [66.84\%]$ | $+7.41\ [+3.39, +11.24]\ (90 / 53)$ | $+13.34\ [+8.15, +18.59]$ | $+0.23\ [-2.36, +2.81]$ |
| $r = 4$ | $27.45\ [58.74\%]$ | $29.73\ [58.71\%]$ | $\mathbf{41.51}\ [58.65\%]$ | $+11.78\ [+7.51, +15.95]\ (101 / 45)$ | $+14.07\ [+8.47, +19.61]$ | $-1.59\ [-4.40, +1.08]$ |

#### Bridge-Aware Residual Calibration & Verified Block-Sparse Kernel

Full specification and hardware cache audit in [`docs/VERIFIED_BLOCK_SPARSE_KERNEL.md`](docs/VERIFIED_BLOCK_SPARSE_KERNEL.md) and [`results/verified_block_sparse_summary.json`](results/verified_block_sparse_summary.json):

- **Bridge-Aware Router Calibration (`bridge_aware=True` in [`darksnail/gemma4.py`](darksnail/gemma4.py)):** Trains the Bruhat-Tits prefix-tree routers directly on the unshielded residual context (`bridge_aware_mode="residual"`), achieving **`100.0%` unshielded needle recall** (`12.50%` routed budget, `0` overlapping blocks with the Beltrami shield) vs. `0.0%` under bridge-blind distillation at $r \ge 5$, and reaching **`100.0%` (`50/50`) live 50-position Banal NIAH recall** across all depths $r \in \lbrace 2, 3, 4, 5 \rbrace$ plus **`99.60%` of dense QASPER F1** (`49.4` vs. `49.6`) under `v0.3.0` `Stiefel-AdamW` + `SAS` calibration.
- **`#![no_std]` Rust SIMD `SparseRouteArena` ([`rust/darksnail_sparse_rs/src/lib.rs`](rust/darksnail_sparse_rs/src/lib.rs), [`darksnail/_sparse_native.py`](darksnail/_sparse_native.py)):** Pre-allocated 64-byte aligned **`796,096`-byte (`777.44 KB < 1.0 MB`, `MAX_S = 16,384`, `MAX_NB = 128`, `MAX_H = 8`, `0` heap allocations)** arena with in-place 3-point Discrete Morse + 256-sample strided stack MAD gate (`apply_morse_mad_gate_f32`), achieving `5.96e-08` float32 salience parity, `0.0` MAD residual, `100%` `BlockLists` index parity, and `99.88%` simulated private L2 hit rate at $S = 6,000$ in a 50M-reference cache simulation against Broadcom BCM2712 (Cortex-A76) geometry (not measured on physical Raspberry Pi 5 hardware).
- **Physical Block-Sparse Prefill & Sub-Linear Decode ([`ultrametric/block_sparse_kernel.py`](ultrametric/block_sparse_kernel.py)):** Native GQA `@triton.jit` `bfloat16`/`float16`/`float32` prefill with vectorized `HiLS` causal landmark blocks (`8.3e-07` parity) and `O(1)`-cached `JSSA`/`CVSA`/`CertKV`/`KVFetch` sub-linear decode (`1.6e-07` block-direct parity), reducing Global-Layer KV-block memory traffic by `50.67%–85.05%` (`5.48x` isolated Global-Layer prefill speedup at $S = 6,000, r = 5$, and `2.05x` end-to-end 60-layer prefill speedup over pre-vectorized `HiLS` on live Gemma 4 31B).

![Global-Layer Block-Sparse Routing Curves](results/verified_block_sparse_colab_curves.png)

---

## 6. Hub-and-Spoke Ecosystem & Hardware Assurance

`projectdarksnail` serves as the central neuro-symbolic and mathematical **Hub**, paired with the universal proof-carrying **`triad-core`** SIMD kernel and **thirteen standalone domain Spokes** (**15-repository architecture**, including newly integrated **`fortchuck` `v0.2.2`** and **`earthsnail` `v0.1.0`**). Across the ecosystem, `14 / 15` repositories enforce machine-checked `0 sorry` Lean 4 formalizations (`projectdarksnail` `v0.5.0` on Lean 4 `v4.36.0`; `13` sibling Lean spokes on `v4.34.0-rc2`, `autoImplicit = false`, pinned Mathlib `de2ef682`, standard axioms only), while `earthsnail` (`v0.1.0`) is pure Rust (`0` external runtime crates, `5/6` `#![forbid(unsafe_code)]`) verified via its 5-gate Miri (`0` UB) / proptest / `0-ULP` lockstep stack. Static-arena crates are evaluated via 50M-reference set-associative LRU cache simulation against Broadcom BCM2712 Cortex-A76 cache geometry ([`scripts/verify_bcm2712_cache.py`](scripts/verify_bcm2712_cache.py), [`results/bcm2712_cache_receipts.json`](results/bcm2712_cache_receipts.json); simulated against BCM2712 cache geometry, not measured on physical Raspberry Pi 5 hardware) alongside zero-install browser workstations (`6` real WebGL2, `8` HTML5 2D/3D Canvas, `1` Fortran/C99/Python CLI; full 15-repository verification matrix in [`DARKSNAIL_ATLAS.md`](DARKSNAIL_ATLAS.md)):

| Repository | Role | Domain & Core Mathematical / Systems Primitives | Formal, Simulated Cache & Hardware Assurance Receipt |
| :--- | :---: | :--- | :--- |
| [`projectdarksnail`](https://github.com/sneed-and-feed/projectdarksnail) (`v0.5.0`) | Hub | Bi-Hemispheric $\times$ Ultrametric `p-RoPE` Sparse Attention (`gemma-4-31B-it` `100%` NIAH at $r=2..5$, `4.50x` less Cold-KV PCIe traffic at `256K`, `1.286 ms` `5-bit` LM head `1.484x` vs. cuBLAS, `91%` B1 / `90%` B2 Loop B `Stiefel-LoRA`, `32K` Fable `CLEAN_PASS`, `Llama-3.1-8B`), Embodied `DarkSnailArc3Agent` + `v0.4.0` JEPA + `v0.5.0` Stall-Activated `@goal_*` Solver (`71 / 183` levels, `5` wins, `22.75%` RHAE, first live Gemma-4 solve `ar25` L2, `0` regressions), Mechanistic Hooks & HTML5 Studio. | `433` Pytest, `0 sorry` Lean 4 `v4.36.0` (`174` `theorem` decls: `OcclusionTriad.lean` `1,447` LOC / `35` thms, `BlockBridge.lean` `864` LOC / `59` thms, `ColdKVBitPlane.lean` `558` LOC / `45` thms, `WeightSpaceSurgery.lean` `394` LOC / `35` thms), `SparseRouteArena` (`796,096 B`, `MAX_S=16384`, `0` allocs) |
| [`triad-core`](https://github.com/sneed-and-feed/triad-core) (`v0.1.1`) | Core Kernel | Universal Proof-Carrying Lean 4 (`TriadCore.lean`, `1,198` LOC, `45` thms, Thms 2.1–2.11) + `#![no_std]` Rust Quad-SIMD (`x86_64` `AVX2+FMA`/`SSE2`, `aarch64` `NEON+FMA`, `wasm32` `simd128`, Scalar) + `25`-symbol C-ABI (`17`+`8`) / Python FFI (`22.63x` geomean speedup) & HTML5 Canvas Studio. | `TriadUniversalArena` (`894,912 B` / `873.94 KB`, `24` partitions, `align(64)`): 50M-ref BCM2712 sim LLd miss `0.02797%` (`< 0.05%`), `0` heap allocs |
| [`stylo`](https://github.com/sneed-and-feed/stylo) (`v0.2.1`) | Spoke | Zero-Weight 240–9,400+ FPS EO/IR Optical Video Tracker & Closed-Loop 6-DOF Spacecraft Terminal GNC: 2D Axial RoPE Medoid Pooling, 1-Sample Morse Innovation Gate, $\mathfrak{so}(C)$ Anti-Swap Cascade & HTML5 Canvas Studio. | `TrackerStateArena` (`677,952 B` / `662.06 KB`, `15` fields, `align(64)`): `15` C-ABI (`darksnail_tracker.h`), 50M-ref BCM2712 sim LLd miss `0.02119%`, `44` tests (`16` Rs + `28` py), Lean 4 `836` LOC / `32` thms (exact parity), `0` swaps |
| [`robosnail`](https://github.com/sneed-and-feed/robosnail) (`v0.1.1`) | Spoke | Embodied Visuomotor Manipulation & ROS 2 Control Kernel: $\mathrm{SE}(2)/\mathrm{SE}(3)$ Kinematic Contact-Chain Sheaves, Kernel-9 2mm Cable Specular Glare Filter, Cavity CSP Docking, Online Rank-2 $\mathfrak{so}(16)$ Cayley Rotor TTT & WebGL2 Studio. | `RoboSnailArena` (`731,456 B` / `714.31 KB`, `19` partitions, `align(64)`): `11` C-ABI (`robosnail.h`), 50M-ref BCM2712 sim LLd miss `0.02286%`, `12` tests (`6` Rs + `6` py), Lean 4 `833` LOC / `32` thms (exact parity), `0` allocs |
| [`lob-triad`](https://github.com/sneed-and-feed/lob-triad) (`v0.1.1`) | Spoke | Zero-Weight Level-3 Limit Order Book (LOB) & Market Microstructure Tomography: $\mathcal H_{\mathrm{clock}} \oplus \mathcal H_{\mathrm{nope}}$ Quote-Flicker Quarantine, 3-Point Morse Glitch/Sweep Gate, $\mathfrak{so}(C)$ Multi-Venue Lead-Lag Tie-Breaking & WebGL2 Studio. | `LOBStateArena` (`254,720 B` / `248.75 KB`, `align(64)`): `10` C-ABI (`lob_triad.h`), `135,985` ticks/s, 50M-ref BCM2712 sim LLd miss `0.00796%`, `24` tests (`11` Rs + `13` py), Lean 4 `1,006` LOC / `26` thms, `0` allocs |
| [`toposnail`](https://github.com/sneed-and-feed/toposnail) (`v0.2.1`) | Spoke | 3D Anisotropic Continuum Topology Optimization & Reference-Free Blind CAD-to-Bionic Engine: Matrix-Free Hexahedral EbE $\mathrm{SO}(6)$ Principal-Stress Rotors, Michell Truss Shielding, Watertight LPBF `.STL`/`.OBJ` Synthesis & HTML5 3D Canvas Studio. | `TopoStateArena` (`1,472,448 B` / `1,437.94 KB`, `15` partitions, `align(64)`): `13` C-ABI (`toposnail.h`), `620` iters/s (`AVX2`), 50M-ref BCM2712 sim LLd miss `0.04601%`, `82` tests (`8` Rs + `74` py), Lean 4 `832` LOC / `32` thms (exact parity), $\beta_2 = 0$ voids |
| [`quakesnail`](https://github.com/sneed-and-feed/quakesnail) (`v0.1.1`) | Spoke | Real-Time 3D Earthquake Early Warning (EEW), Waveform Picking & Hypocenter Inversion: 3-Band Morse Glitch Shielding, $\mathfrak{so}(C)$ Multi-Wavefront Phase Association (`P`, `S`, `PKP`, `PKIKP`), Damped Huber-IRLS 3D Raytracing & WebGL2 Studio. | `QuakeSnailArena` (`1,758,016 B` / `1,716.81 KB`, `align(64)`): `12` C-ABI (`quakesnail.h`), 50M-ref BCM2712 sim LLd miss `0.05494%`, `317` tests (`10` Rs + `307` py), Lean 4 `902` LOC / `24` thms, `0` glitch triggers, `94.5%` 3D RMSE drop |
| [`g3vm`](https://github.com/sneed-and-feed/g3vm) (`v0.7.0`) | Spoke | 3D Geological Velocity, Thomsen TTI Elastic, Lunar Seismic-Radar Dielectric & Global Crust-to-Core Double-Difference LET Modeler: $\mathrm{SO}(6)$ Kelvin-Mandel Rotors, Borehole Beltrami Spike Shielding, Out-of-Core `SEG-Y` Streaming & HTML5 Canvas Studio. | `0 sorry` Lean 4 (`OcclusionTriad.lean`, `822` LOC / `32` thms), `27` pytest, `83.9%–95.8%` Blind LET RMSE reduction, Z-slab streaming (`42.7–97.1 KB` LET heap, `< 35 MB` ceiling) |
| [`bmhd`](https://github.com/sneed-and-feed/bmhd) (`v0.4.0`) | Spoke | 3D Non-Stellarator-Symmetric Ideal MHD & Multi-Region Relaxed-Flow (`Flow-MRxMHD` / `SPEC`) Equilibrium Solver: Sub-Alfvénic $\tilde\mu_i = \mu_i / (1 - M_i^2)$ Beltrami Shells, Bernoulli Interface Jump Conservation, KAM Guards & HTML5 Canvas Studio. | `0 sorry` Lean 4 (`OcclusionTriad.lean`, `1,006` LOC / `26` thms), `67` pytest, `#1` across 5 blind plasma scenarios, Z-slab streaming (`2.33 MB` active `tracemalloc`, `< 35 MB` cap) |
| [`oatse`](https://github.com/sneed-and-feed/oatse) (`v0.2.1`) | Spoke | 3D/4D Ocean Acoustic Thermocline, SOFAR Shadow-Zone Ray-Refraction & Seabed Synthetic Aperture Sonar (SAS) Impedance Inversion Engine: Mackenzie/Munk Profiles, `BeltramiCastShell` Target Recovery, $M_2$ Internal-Tide Splitting & HTML5 Canvas Studio. | `0 sorry` Lean 4 (`OcclusionTriad.lean`, `816` LOC / `32` thms), `25` pytest, `100%` sub-meter SAS target spike recovery, Z-slab streaming (`1.30–1.60 MB` active `tracemalloc`, `< 35 MB`) |
| [`astrosnail`](https://github.com/sneed-and-feed/astrosnail) (`v0.2.1`) | Spoke | Time-Domain Astrophysics Outlier Engine, Crowded-Field Sub-Pixel Astrometry & 3D Cosmic-Web Tomography Workstation: Kepler/FRB Transient Morse Triage, 2MASS/JPL Horizons `RoPE2D` Medoid Tracking, Force-Free Outflow Cavities & HTML5 3D Canvas Studio. | `AstroSnailArena` (`1,012,352 B` / `988.63 KB`, `align(64)`, `0` allocs, `10k`-iter audit): `18` C-ABI (`astrosnail_core.h`), `763` tests (`14` Rs + `749` py), Lean 4 `697` LOC / `25` thms, `27 / 27` blind wins, `1,088` FPS |
| [`cellsnail`](https://github.com/sneed-and-feed/cellsnail) (`v0.3.1`) | Spoke | 1D Chromosomal Copy Number Variation (CNV) & Focal Amplicon Detection Engine for Single-Cell Genomics: Coordinate-Validated (`chr:start-end`) Boundary-Resetting Discrete Morse Stencils, Multi-Cohort GEO/ClinVar Validation & WebGL2 Studio. | `CellSnailArena` (`1,303,360 B` / `1,272.81 KB`, `align(64)`): `34` C-ABI (`cellsnail_rs.h`), 50M-ref BCM2712 sim LLd miss `0.04073%`, `599` tests (`22` Rs + `577` py), Lean 4 `1,367` LOC / `43` thms, `0` allocs |
| [`netsnail`](https://github.com/sneed-and-feed/netsnail) (`v0.2.1`) | Spoke | Deterministic 128 Hz Multiplayer Netcode, `320 KB` Sub-Tick 30-Plate Rewind, 1-Bit Voxel DDA, Mutual Occluder Horizon Cutoff & Anti-DMA Minkowski Reachability PVS: 3-Point Morse Lag-Switch Gate, `0-ULP` Cross-ISA Lockstep & WebGL2 + WASM32 Studio. | `NetTwinArena` (`1,572,864 B` / `1,536.00 KB`, `align(64)`): `26` C-ABI / `27` WASM, 50M-ref BCM2712 sim LLd miss `0.01029%`, `40` tests (`13` Rs + `27` py), Lean 4 `NetSnail.lean` (`421` LOC / `16` thms, exact parity), `0` DMA leak bits |
| [`fortchuck`](https://github.com/sneed-and-feed/fortchuck) (`v0.2.2`) | Spoke | Coupled Box/Simplex $\times$ Multi-Stiefel Quasi-Newton Optimizer (Fortran 2018 + ANSI C99/C11/C++17 + Python): Caller-Supplied `work`/`iwork` Zero-Allocation Workspace ABI, `16`-Thread OpenMP & `100%` Solve Rate across `40`-Seed / `3,520`-Run Blind Benchmark (CLI/C/Python library). | `0` heap/pack/IO via `nm -u` across `8/8` F2018 objects, `8` C-ABI (`fortchuck.h`, `96B`/`88B`), `58` pytest + F2018 suite, `0 sorry` Lean 4 (`Fortchuck.lean`, `2,074` LOC, `15` headline thms) |
| [`earthsnail`](https://github.com/sneed-and-feed/earthsnail) (`v0.1.0`) | Spoke | Zero-Dependency Pure-Rust Seismological Workbench (`0` external runtime crates, `5/6` crates `#![forbid(unsafe_code)]`): MiniSEED/SAC/StationXML I/O, FDSN/SeedLink Streaming, Taper/Filter/Response DSP & WebGL2 + WASM32 Studio. | `ScratchWorkspace` (`3.68 MiB` cold RSS vs. `195.60 MiB` ObsPy, `53.2x` lower): `33` C-ABI / `36` WASM (`+simd128`), `113` tests (`101` Rs + `7` CLI + `5` py), 5-gate Miri `0` UB + proptest + `0-ULP` lockstep |

---

## 7. Quickstart, Tests & Citation

### 7.1 Repository Structure

```text
darksnail/
├── checkpoints/
│   ├── goal_dsl_v05/
│   │   ├── SHA256SUMS.txt                                             # Pinned SHA-256 checksum for v0.5.0 Goal-DSL Stiefel-LoRA
│   │   └── gemma4_arc3_v05_goal_dsl_stiefel_lora.safetensors          # v0.5.0 6-family @goal_* Stiefel-LoRA (18.60 MiB, 80.0% val, sha256:fd4c5a98)
│   ├── jepa_v04/
│   │   ├── SHA256SUMS.txt                                             # Pinned SHA-256 checksums for v0.4.0 JEPA delta sidecars
│   │   ├── spherical_fork_jepa_v04_wide.safetensors                   # Unified 5.10M wide Fork-JEPA + calibrated VL-JEPA gate (19.84 MiB, sha256:2c0a3ee5)
│   │   └── vljepa_callosal_gate_v04.safetensors                       # Standalone 99K VLJEPACallosalGate (388.0 KiB, AUROC=1.000, sha256:c07e6f63)
│   ├── router_sidecars/
│   │   ├── SHA256SUMS.txt                                             # Pinned SHA-256 checksums for all committed router sidecars
│   │   ├── gemma4_31b_router_v5_dec2026.safetensors                   # Pinned v0.3.0 KV-grouped binary D-LSA Gemma 4 31B sidecar (30.53 MB / 29.11 MiB, sha256:a2dd88bf)
│   │   ├── gemma4_31b_router_v4.safetensors                           # Pre-warmed v0.2.0 Gemma 4 31B router sidecar (85.38 MB / 81.43 MiB)
│   │   └── llama31_8b_router_v3.safetensors                           # Pre-warmed Llama 3.1 8B V4 Triad router sidecar (12.12 MB / 11.56 MiB)
│   └── weight_space_surgery/
│       ├── SHA256SUMS.txt                                             # Pinned SHA-256 checksums for Track 1-3 delta sidecars
│       ├── gemma4_lmhead_transform_5bit.safetensors                   # Track 1: 5-bit (4+1) Block-Hadamard + PCA-8 LM-head transform (8.21 MiB)
│       ├── gemma4_neuron_surgery_patch.safetensors                    # Track 2: Reversible L29/35/41 q_nope + MLP surgery patch (24.66 KiB, 0.0 revert)
│       ├── gemma4_arc3_dsl_stageB1_offline_stiefel_lora.safetensors   # Track 3 / Loop B: Stage B1 64-step 91% n=100 POMDP DSL Stiefel-LoRA peak (18.60 MiB)
│       └── gemma4_arc3_dsl_overnight_stiefel_lora.safetensors         # Track 3 / Loop B: Stage B2 80-step 90% n=100 POMDP DSL Stiefel-LoRA final (18.60 MiB)
├── darksnail/
│   ├── __init__.py                              # Package exports
│   ├── _sparse_native.py                        # Zero-copy ctypes bridge to #![no_std] Rust SparseRouteArena (MAX_S=16384)
│   ├── antenna.py                               # ZenoAmygdalaController, FPRM Cauchy halting & DarkSnailSystem2Adaptor
│   ├── arc3.py                                  # DarkSnailArc3Agent: Tri-Channel Splitter, ContactGraphSheaf, TropicalStateLatchSheaf, GF(q) & Elastic-Anvil SE(2) x FSA solvers
│   ├── arc3_system2.py                          # Multimodal Gemma 4 31B System-2: SARBLOH 256x256 Blueprint, OPINE + VL-JEPA triggers, 1-prefill fix & Retrodiction DSL
│   ├── auto_finetune.py                         # Riemannian Stiefel-LoRA, Shared-Prefix-Masked APEX, On-Policy RLVR & Answer-Focused Sparse Co-Adaptation
│   ├── bitplane_lmhead.py                       # Exact 2-stage 4-bit & 5-bit (4+1) Bit-Plane Q8_0 LM head with fused Triton GEMV/TC & zero-loop GPU argmax
│   ├── cold_kv.py                               # Tiered VRAM -> Pinned RAM -> Read-Only mmap Cold-KV cache with zero-write SSD guarantee
│   ├── fable_eval.py                            # High-entropy 32K two-hop Fable generator, 6-rung grader & routing ablation harness
│   ├── gcs_fast_loader.py                       # Bounded-RAM 16-worker parallel byte-range GCS / safetensors streaming loader (0 B tmpfs)
│   ├── gemma4.py                                # Gemma 4 31B p-RoPE splitter, SurgicalGemma4Attention, Stiefel-AdamW + SAS warmup, 16-pt IG Blind-Head 4-bit & COBS
│   ├── goal_distiller_v5.py                     # v0.5.0 Option 3: CrossLevelRelationalGoalDistiller, CrossResetPrefixTabu, ActionEquivalencePruner & StallGuidedBeamPlanner
│   ├── hooks.py                                 # Composable Mechanistic Interpretability & Spherical Lie-Algebraic Steering Hooks
│   ├── jepa_sidecar.py                          # v0.4.0 SphericalForkJEPASidecar, LeWM SIGReg, Slow SVReg, Causal-JEPA, DriftRecoveryPool & VLJEPACallosalGate
│   ├── longbench.py                             # LongBench QASPER (legacy/symmetric/split-conformal Wagner probe) & 50-position Banal NIAH evaluators
│   ├── neuron_surgery.py                        # Gemma4ArchitectureGuard, contrastive p-RoPE q_nope & MLP localizer, and bit-exact SurgicalInterventionContext
│   ├── readout.py                               # SkewSymmetricTriadOperator, DarkSnailCanvasReadout, ContinuousSpectralFieldReadout, SlowFastTriadCascade & RoPE2DMedoidPooler
│   ├── shell.py                                 # BeltramiCallosalShell, infer_arc_output_shape_beltrami & extract_beltrami_pullback_canvas
│   ├── synthetic_pomdp_curriculum.py            # Zero-leakage 5-family 64x64 grid-POMDP generator, Hamilton-weighted splits & format/content evaluator
│   ├── weight_space.py                          # Orthogonal Block-Hadamard + PCA-8 RotatedBitPlaneQ8LMHead & delta-only safetensors I/O
│   └── window_expand.py                         # Contiguous EXPAND=12 + 3-point Discrete Morse-MAD DMA coalescing selector
├── docs/
│   ├── DARKSNAIL_V05_STALL_GOAL_SOLVER.md       # v0.5.0 Option 3 Stall-Activated Goal Solver, Option 4 @goal_* VLM DSL & Stage 2 71/183 4-arm ablation specification
│   ├── DARKSNAIL_V04_JEPA_CROSS_POLLINATION.md  # v0.4.0 Spherical Fork-JEPA, VL-JEPA Callosal Gate, Lean v4.36.0 & Stage 4 4-arm ablation specification
│   ├── DARKSNAIL_GEMMA4_31B_ARCHITECTURE.md     # Canonical Gemma 4 31B, v0.3.0 KV-grouped D-LSA & ARC-AGI-3 architecture specification
│   ├── EXPERIMENT_RESULTS.md                    # Detailed ARC-AGI-1, LongBench/NIAH, Cold-KV/Bit-Plane/Fable, ARC-AGI-3, Pillar 4, v0.4.0 JEPA & BCM2712 archive
│   ├── VERIFIED_BLOCK_SPARSE_KERNEL.md          # Lean 4 BlockBridge (59 thms) & #![no_std] Rust SIMD block-sparse kernel specification
│   └── WEIGHT_SPACE_SURGERY_AND_STIEFEL_LORA.md # Track 1-3 Weight-Space 5-bit LM Head, p-RoPE Surgery & Stiefel-LoRA specification & receipts
├── formalization/                               # Lean 4 v4.36.0 (174 theorem decls, 23 lemmas, 3,263 LOC, 0 sorry)
│   ├── BlockBridge.lean                         # Block-bridge, CVSA, CertKV, dilution & LARK proofs (864 LOC, 59 thms)
│   ├── ColdKVBitPlane.lean                      # Tiered Cold-KV, EXPAND=12 DMA coalescing & Bit-Plane Q8_0 proofs (558 LOC, 45 thms)
│   ├── OcclusionTriad.lean                      # Triad, SO(6), MHD, Kuramoto, Petri, FPRM, Morse+MAD & Thm 14 Drift/Fork-JEPA proofs (1,447 LOC, 35 thms + 23 lemmas)
│   └── WeightSpaceSurgery.lean                  # Block-Hadamard, 5-bit (4+1), p-RoPE surgery & Stiefel-LoRA proofs (394 LOC, 35 thms)
├── llama_surgery/                               # SurgicalLlamaAttention & KV-grouped binary D-LSA TriadTopologyRouter
├── ultrametric/                                 # Physical Triton block-sparse prefill (HiLS) & JSSA/CVSA/CertKV/KVFetch decode kernels
├── rust/darksnail_sparse_rs/                    # #![no_std] Rust SIMD SparseRouteArena (MAX_S=16384, 796,096 B, 0 heap allocs, Morse+MAD gate)
├── studio/darksnail_portable_studio.html        # Standalone zero-install HTML5 Canvas interactive studio
├── notebooks/
│   ├── darksnail_v05_goal_solver_colab.ipynb                # Turnkey v0.5.0 Cloud Run / Colab Option 3 + Option 4 @goal_* + Goal-DSL Stiefel-LoRA + 71/183 4-arm suite
│   ├── darksnail_v04_jepa_colab.ipynb                       # Turnkey v0.4.0 Cloud Run / Colab Spherical Fork-JEPA + VL-JEPA Gate + 4-Arm 25-Game ARC-AGI-3 suite
│   ├── darksnail_weight_space_surgery_overnight_colab.ipynb # Turnkey Colab / Cloud Run Pillar 4 overnight suite (Tracks 1-3 + n=200 QASPER + 100-ep Loop B)
│   ├── darksnail_weight_space_surgery_colab.ipynb           # Fast 1-hour validation suite for Tracks 1-3 on Cloud Run RTX PRO 6000
│   ├── darksnail_longctx_hyperopt_colab.ipynb               # Live RTX PRO 6000 / Colab suite for Cold-KV 64K-256K, Bit-Plane Q8_0 LM head & Fable 32K
│   ├── darksnail_dec2026_research_colab.ipynb               # Turnkey v0.3.0 A100/H100/RTX PRO 6000 research suite (Track A NIAH/QASPER + Track B ARC-AGI-3)
│   ├── darksnail_arc3_colab.ipynb                           # Google Colab GPU notebook for ARC-AGI-3 (25 games + Gemma 4 31B)
│   ├── darksnail_bridge_aware_r5_colab.ipynb                # Google Colab GPU notebook for Bridge-Aware Router Calibration at r >= 5
│   ├── darksnail_v2_colab.ipynb                             # Google Colab GPU notebook for ARC-AGI-1 & LongBench QASPER/NIAH
│   └── darksnail_verified_block_sparse_colab.ipynb          # Google Colab GPU notebook for verified Global-Layer block-sparse routing
├── papers/
│   ├── darksnail_gemma4_arc3_preprint.md        # Preprint: Scaling to Gemma 4 31B & Interactive Fluid Intelligence on ARC-AGI-3
│   └── darksnail_v2_preprint.md                 # Preprint: Core Bidirectional Synthesis of Ultrametric Hydrodynamics & Neuromorphic Reasoning
├── results/                                     # Verified benchmark JSONs, v0.4.0 Stage 4 receipts, predictions, BCM2712 cache receipts & plots
├── scripts/
│   ├── gcp_gpu_runner/                          # Headless GCP Cloud Run RTX PRO 6000 Blackwell sm_120 Dockerfile, Papermill runner & GCS stager
│   ├── audit_gfm_math.py                        # 22-rule GFM & KaTeX compliance linter
│   ├── benchmark_block_sparse_gemma4.py         # Global-Layer block-sparse attention throughput & traffic profiler
│   ├── check_shape_and_pullback_generalization.py # Train vs. eval split generalization verifier
│   ├── evaluate_darksnail_arc.py                # ARC-AGI-1 evaluator
│   ├── evaluate_darksnail_arc3.py               # ARC-AGI-3 25-game interactive evaluator
│   ├── stress_adversarial.py                    # Adversarial & numerical invariant stress suite
│   ├── verify_bcm2712_cache.py                  # Broadcom BCM2712 Cortex-A76 cache simulator & static allocator auditor
│   └── verify_block_bridge_theorems.py          # Numerical cross-check for BlockBridge.lean theorems
└── tests/                                       # 28 test suites (433 unit & integration tests, including test_v05_goal_solver.py, test_jepa_sidecar_v04.py & test_receipt_integrity_and_ci.py)
```

### 7.2 Mechanistic Interpretability & Standalone Hooks (`darksnail.hooks`)

[`darksnail/hooks.py`](darksnail/hooks.py) packages Project DarkSnail's residual-stream telemetry, norm-preserving $\mathfrak{so}(M)$ activation steering, anisotropic cone debiasing, and Proportional RoPE (`p-RoPE`) subspace separation into four zero-weight-training PyTorch forward hooks managed by `DarkSnailHookSession`:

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

# Auto-detects model.model.layers (Llama L=16) or model.language_model.layers (Gemma 4 Global L=29)
# and guarantees handle.remove() cleanup on exit or exception:
with DarkSnailHookSession(model, hooks=[probe, steerer, gram, (29, prope)]):
    _ = model(input_ids)

telemetry = probe.last_telemetry       # condensed_shell (B, 32, 4096), tier1_outlier_indices, zeno_flux_phi_lh
resonances = gram.last_telemetry       # gram_resonances, p_callosal, relu_callosal_margin
```

### 7.3 Unit Test Suite & GFM Math Audit

```bash
pip install -e . pytest
pytest -v
python scripts/audit_gfm_math.py README.md docs/DARKSNAIL_V05_STALL_GOAL_SOLVER.md docs/DARKSNAIL_V04_JEPA_CROSS_POLLINATION.md docs/EXPERIMENT_RESULTS.md DARKSNAIL_ATLAS.md
```

### 7.4 Citation

If you use **Project DarkSnail** in your research or engineering workflows, please cite:

```bibtex
@software{projectdarksnail_2026,
  author       = {Cohen, Noah},
  title        = {Project DarkSnail: Bi-Hemispheric x Ultrametric Triad Synthesis},
  year         = {2026},
  version      = {0.5.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.23497692},
  url          = {https://doi.org/10.5281/zenodo.23497692}
}
```

### 7.5 License

Dedicated to the public domain under the [Creative Commons CC0 1.0 Universal](LICENSE) legal code.
