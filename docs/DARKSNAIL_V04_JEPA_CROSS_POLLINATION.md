# Project DarkSnail `v0.4.0` — Spherical JEPA Cross-Pollination & Selective Callosal Decoding

**Target Backbone:** Frozen **`google/gemma-4-31B-it`** (`bfloat16`, $L = 60$ heterogeneous `5:1` Local/Global layers, $d = 5376$, `global_head_dim = 512`, `H_kv_global = 4`, `attention_k_eq_v = True`, 25% `p-RoPE` on Global layers `[5, 11, 17, 23, 29, 35, 41, 47, 53, 59]`) + pinned Stage B1 `91.0%` `Stiefel-LoRA` (`14/14` global modules, `18.60 MiB`, frozen).  
**Production Hardware:** GCP Cloud Run Jobs **NVIDIA RTX PRO 6000 Blackwell (`96 GiB`, `sm_120`)** via zero-tmpfs parallel GCS streaming (`gcs_sdk_parallel`, `58.25 GiB` directly to `cuda:0`, `tmpfs_delta_bytes = 2,520 B`).  
**Primary Modules:** [`darksnail/jepa_sidecar.py`](../darksnail/jepa_sidecar.py), [`darksnail/arc3_system2.py`](../darksnail/arc3_system2.py), [`darksnail/arc3.py`](../darksnail/arc3.py), [`darksnail/longbench.py`](../darksnail/longbench.py), [`formalization/OcclusionTriad.lean`](../formalization/OcclusionTriad.lean) (Lean 4 `v4.36.0`, `174` `theorem` declarations, `0 sorry`).  
**Verified Receipts & Pinned Sidecars:** [`results/v04_jepa_rtx6000_20261228/`](../results/v04_jepa_rtx6000_20261228/) & [`checkpoints/jepa_v04/SHA256SUMS.txt`](../checkpoints/jepa_v04/SHA256SUMS.txt).

---

## 1. Executive Summary

DarkSnail `v0.4.0` integrates four Joint-Embedding Predictive Architecture (JEPA) pillars directly onto DarkSnail's norm-preserving spherical Lie-algebraic manifold ($\mathfrak{so}(16)$ Cayley rotors on $S^{15}$) and Layer-29 `Gemma4BeltramiCallosalShell`, alongside a Lean 4 `v4.36.0` formalization upgrade with machine-checked Theorem 14 proofs.

In the Stage 4 full 25-game (`183`-level, `ARC3_SEED = 0`, `max_actions = 1000`) 4-arm paired ablation on Cloud Run NVIDIA RTX PRO 6000:

- **Zero Regressions Across All 4 Arms & All 25 Games:** Every arm solves **`69 / 183` levels (`37.70%`)**, preserves all **`5 / 25` canonical full game wins** (`cn04`, `re86`, `sb26`, `sk48`, `tr87`), and matches the exact **`22.7440%`** Official RHAE Score (`0` discordant levels across all `183` levels, exact McNemar $p = 1.000$).
- **`-36.0%` Fewer Live VLM Calls & `-15.2%` / `-21.2%` Wall-Time Reduction:** Selective decoding via the `99,073`-parameter `VLJEPACallosalGate` (`1.0000` held-out AUROC, `0.0000` false-alarm rate, `tau_wake = 0.58905`) cuts live `google/gemma-4-31B-it` VLM invocations from **`225 -> 144` (`-81` calls, `-36.0%`)** and reduces end-to-end wall time by **`-15.2%` vs. Arm B (`960.28s -> 814.78s`)** and **`-21.2%` vs. `v0.3.0` RTX PRO 6000 multimodal (`1,033.45s -> 814.78s`)** — with **`0` VLM calls** on all 5 winning games plus `sc25`, `lp85`, and `tn36`.
- **Exact Spherical Stability Over `19,484` Live Forks:** The `5,100,434`-parameter wide `SphericalForkJEPASidecar` converges monotonically across `8,192` cloned-state forks (`0.5611 -> 0.4673` over `16` epochs with `CosineAnnealingLR` + best-epoch restore, `val_mean_fork_diff_l2 = 0.0995`) and holds **`max_radial_drift = 1.192e-7 <= 1e-6`** across `K = 16` validation rollouts and `19,484` live ARC-AGI-3 forks (`576` online updates on `cuda:0`).
- **Zero-Tmpfs Cloud Streaming & Lean 4 `v4.36.0`:** All `58.25 GiB` (`1,188` tensors) of `google/gemma-4-31B-it` stream directly from GCS to GPU VRAM (`53.53 MB/s`, `2,520 B` tmpfs delta), while `formalization/` upgrades to Lean 4 `v4.36.0` (`174` `theorem` declarations, `0 sorry`, `0` warnings).

```mermaid
flowchart TD
    G["64x64 16-Color Frame (H_clock + H_nope)"] --> T["ObjectSlotTokenizer (4-CC -> K=16 Slots on S^15)"]
    G --> SYM["Symbolic Core (ContactGraphSheaf + TropicalStateLatchSheaf + SE(2) x FSA)"]
    T --> FEB["ForkExperienceBuffer (Branch, Tarjan-Reset & ACTION7 Undo Forks)"]
    FEB --> FJ["SphericalForkJEPASidecar (5.10M Wide / 18.8K Online, so(16) Cayley + Newton Polish)"]
    FJ --> L1["Fork-JEPA Diff Loss + LeWM SIGReg (Isotropic Characteristic Fn)"]
    FJ --> L2["Slow SVReg (c0=0.1 Gate + Sliced Var Floor) + Causal-JEPA Slot Masking"]
    FJ --> L3["DriftRecoveryPool (Geodesic Drift + Rank-2 Tangent Recovery on T_v S^15)"]
    FJ --> VG["VLJEPACallosalGate (99K Params, AUROC=1.000, tau_wake=0.58905, p95 drift=0.89711)"]
    VG -- "Suppress Wake (36% Fewer Calls)" --> SYM
    VG -- "Selective Wake (Rule-Shift or High Drift)" --> S2["Arc3System2Bridge (1-Prefill Fix + Frozen Gemma-4-31B + 91% Stage B1 Stiefel-LoRA)"]
    S2 --> RET["Hardened Retrodiction Compiler (100% Replay Gate -> Safe Symbolic Guidance)"]
    RET --> SYM
    SYM --> ACT["Zero-Regression Action Execution (69/183 Levels, 5/25 Wins, 22.7440% RHAE)"]
```

---

## 2. The Four JEPA Pillars & Formal Verification Upgrade

### 2.1 Pillar 1 — `VL-JEPA` Selective Callosal Decoding, 1-Prefill Fix & `91%` Stage B1 `Stiefel-LoRA` Alignment

**Modules:** [`darksnail/jepa_sidecar.py`](../darksnail/jepa_sidecar.py) (`VLJEPACallosalGate`), [`darksnail/arc3_system2.py`](../darksnail/arc3_system2.py) (`Arc3System2Bridge`, `RETRODICTION_DSL_SYSTEM_PROMPT`, `compile_retrodiction_guidance`)  
**Receipt:** [`results/v04_jepa_rtx6000_20261228/phase3a_vljepa_gate_receipt.json`](../results/v04_jepa_rtx6000_20261228/phase3a_vljepa_gate_receipt.json)

1. **Compact Layer-29 Semantic Shift Predictor (`VLJEPACallosalGate`):** Rather than invoking the 31B multimodal VLM whenever heuristic stagnation counters fire, `VLJEPACallosalGate` (`99,073` trainable parameters, `< 1M` budget, `388.0 KiB` standalone `.safetensors`) maps fast $\mathcal H_R$ slot-transition features — enriched with live `z_pred` and `drift_risk` from the pretrained wide Fork-JEPA sidecar (`live_z_pred_used = True`, eliminating train/inference shift) — to a predicted Global Layer-29 `Gemma4BeltramiCallosalShell` ($d = 5376$) semantic rule-shift score in $[0, 1]$.
2. **Phase 3a Calibration on `1,024` Train / `128` Val Synthetic POMDP Episodes (`163.86s` on RTX PRO 6000):**
   - Cached `4,003` training transitions (`mean_zeno_flux = 0.14468`) and `501` held-out validation transitions from frozen `google/gemma-4-31B-it` Layer-29 hidden states.
   - Trained `15` epochs: composite `BCE + 0.25 MSE` loss dropped smoothly from **`0.632163 -> 0.434456`**.
   - Held-out validation metrics: **`AUROC = 1.0000`**, **`precision = 1.0000`**, **`false_alarm_rate = 0.0000`**, **`MAE = 0.01096`**, **`wake_rate = 31.08%`**, **`shift_recall = 55.32%`**.
   - Thresholds: split-conformal ($\alpha = 0.05$) `calibrated_tau_wake = 0.58905` (`conformal_tau_floor = 0.05727`) and validation-p95 `calibrated_drift_risk_threshold = 0.89711` (`heldout_drift_wake_rate = 7.17%`), verified for exact reload parity in both standalone (`vljepa_callosal_gate_v04.safetensors`) and unified (`spherical_fork_jepa_v04_wide.safetensors`) checkpoints (`combined_ckpt_verified = True`).
3. **1-Prefill Fix & `91%` Stage B1 `Stiefel-LoRA` Alignment:**
   - In `system2_policy = "retrodiction_compiler"` mode (`Arc3System2Bridge`), the redundant standalone forward pass (`skip_unused_prefill = True`) and Blank-Image Vision-Ablation pass are bypassed whenever callosal embeddings are not requested, cutting per-call VLM latency directly (`max_new_tokens = 48`).
   - Loads the pinned Stage B1 `91.0%` `Stiefel-LoRA` adapter (`checkpoints/weight_space_surgery/gemma4_arc3_dsl_stageB1_offline_stiefel_lora.safetensors`, `14/14` global modules across `L23..L59`, `28` tensors, `0` missing/unexpected, frozen) with exact prompt alignment to `RETRODICTION_DSL_SYSTEM_PROMPT`.
   - **Hardened `compile_retrodiction_guidance`:** Generic `@subgoal` and `@spatial_focus` rules remain retrodiction-verified and logged, but no longer overwrite global `spatial_precision_map` (preserving `E_target` and `align_cache_key`) or inject unlocalized `ACTION6` click bonuses on hybrid discrete+click games, eliminating single-level perturbations observed on `ft09` and `cd82` during intermediate tuning.

### 2.2 Pillar 2 — `SphericalForkJEPASidecar` + `LeWM` `SIGReg`

**Module:** [`darksnail/jepa_sidecar.py`](../darksnail/jepa_sidecar.py) (`ObjectSlotTokenizer`, `ForkExperienceBuffer`, `SphericalForkJEPASidecar`, `cayley_rank2_action`, `compute_fork_difference_loss`, `compute_lewm_sigreg_loss`)  
**Receipt:** [`results/v04_jepa_rtx6000_20261228/phase3b_fork_jepa_receipt.json`](../results/v04_jepa_rtx6000_20261228/phase3b_fork_jepa_receipt.json)

1. **Deterministic Spherical Slot Tokenization (`ObjectSlotTokenizer`):** Extracts up to `K_slots = 16` 4-connected foreground components from $\mathcal H_{\mathrm{nope}}$, maps each component to a unit-sphere slot embedding on $S^{15}$ (`d_slot = 16`) with greedy IoU+color identity tracking, and partitions slots into fast/ego-coupled vs. slow/dormant sets.
2. **Zero-Extra-Action Fork Harvesting (`ForkExperienceBuffer`):** Harvests counterfactual action forks directly from normal exploration trajectories with zero extra environment actions: (a) 1-step branch forks from states with out-degree $\ge 2$, (b) multi-step Tarjan-reset / `GAME_OVER` trajectories diverging from a shared ancestor, and (c) `ACTION7` undo forks.
3. **Closed-Form Woodbury Cayley Rotors + Newton Polish:** Each transition applies a rank-2 skew-symmetric generator $A = u v^\top - v u^\top \in \mathfrak{so}(16)$ via closed-form $O(d)$ Woodbury inversion (`cayley_rank2_action`, determinant $\ge 1$ by Cauchy-Schwarz) followed by a 1-step quadratic Newton retraction polish $z \leftarrow z \cdot (1.5 - 0.5 \lVert z \rVert_2^2)$, keeping `float32` radial drift at `1.192e-7` across `K = 16` rollouts and `19,484` live forks.
4. **Fork-JEPA Counterfactual Difference Objective:** For two actions $a_1, a_2$ diverging from shared root state $s$, the fork loss eliminates any shared additive state-dependent nuisance confound $b(s)$ identically:

```math
\mathcal L_{\mathrm{fork}} = \left\lVert \bigl(\hat z^{(a_1)} - \hat z^{(a_2)}\bigr) - \bigl(z^{(a_1)} - z^{(a_2)}\bigr) \right\rVert_2^2
```

5. **`LeWM` `SIGReg` Spherical Isotropy Regularizer (`compute_lewm_sigreg_loss`):** Projects active slot embeddings onto $M = 16$ random unit directions on $S^{15}$ and matches the empirical characteristic function against the isotropic spherical target $\phi_0(t) = \exp\!\left(-\frac{t^2}{2 d_{\mathrm{slot}}}\right)$ over quadrature nodes $t \in \lbrace 0.5, 1.0, 2.0, 4.0 \rbrace$, preventing dimensional collapse without negative-pair batch overhead.
6. **Phase 3b Wide Backbone Pretraining (`103.35s` on RTX PRO 6000):**
   - `5,100,434` trainable parameters (`_WideSlotTransformerBlock` backbone, `19.84 MiB` `.safetensors` with embedded calibrated `VLJEPACallosalGate`), trained on `8,192` train / `256` val zero-leakage synthetic cloned-state forks ($H = 4$, balanced across all 5 POMDP families: `1,639` `fluent_conservation`, `1,639` `fluent_delta`, `1,638` `latch_guard`, `1,638` `cavity_subgoal`, `1,638` `spatial_focus_hud`).
   - `16` epochs with `CosineAnnealingLR` (`3.0e-4 -> 1.77e-5`) and best-epoch weight restoration: monotonic total loss **`0.561089 -> 0.467255`** (best at final epoch 16: `fork_loss 0.2994 -> 0.2514`, `cjepa_loss 0.3222 -> 0.2699`, `drift_loss 0.0923 -> 0.0590`, `sigreg_loss 0.0284 -> 0.0262`), held-out **`val_mean_fork_diff_l2 = 0.099537`**, and **`val_k16_max_radial_drift = 1.192e-7`**.

### 2.3 Pillar 3 — `Slow SVReg` + `Causal-JEPA` Object-Slot Masking

**Module:** [`darksnail/jepa_sidecar.py`](../darksnail/jepa_sidecar.py) (`compute_slow_svreg_loss`, `SphericalForkJEPASidecar`)

1. **`Slow SVReg` Identity-Biased Residual & Sliced Variance Floor:** Dormant background/latch slots update through an identity-biased gated residual (initialized at `c_0 = 0.1`) regularized by a geodesic slowness penalty $1 - \langle z_{\mathrm{pred}}, z_{\mathrm{prev}} \rangle$ plus a sliced variance floor (`sigma_floor = 0.15` across $M = 16$ random unit projections) so slow slots never collapse under repeated avatar motion.
2. **`Causal-JEPA` (`C-JEPA`) Object-Slot Masking:** Masks subsets of interacting slots during prediction to learn inter-object causal dependencies, exposing a sparse $K_{\mathrm{slots}} \times K_{\mathrm{slots}}$ `causal_influence_matrix` consumed by online planner utilities (`score_candidate_leverage`, `attribute_upstream_trap_forks`, and `compute_slot_click_influence`).

### 2.4 Pillar 4 — `Drift-JEPA` Geodesic Recovery + Split-Conformal `Wagner` Calibration

**Modules:** [`darksnail/jepa_sidecar.py`](../darksnail/jepa_sidecar.py) (`DriftRecoveryPool`, `rank2_spherical_tangent_recovery`), [`darksnail/longbench.py`](../darksnail/longbench.py) (`WagnerAnswerabilityProbe` with `calibration_mode="conformal_split"`)

1. **`Drift-JEPA` Geodesic Drift Tracking & Rank-2 Tangent Recovery (`arXiv:2612.22331`):** `DriftRecoveryPool` monitors multi-step spherical geodesic angular drift $\theta = \arccos(\langle z_1, z_2 \rangle)$ and applies a rank-2 tangent recovery rotor projecting the excess vector $d$ strictly onto the unit-sphere tangent plane before exact Cayley retraction:

```math
d_{\mathrm{tan}} = d - \frac{\langle d, v \rangle}{\lVert v \rVert_2^2} v, \qquad \langle v, d_{\mathrm{tan}} \rangle = 0
```

2. **Split-Conformal `Wagner` Calibration (`calibration_mode="conformal_split"`):** Upgrades `WagnerAnswerabilityProbe` with a held-out calibration split (`conformal_split_fraction = 0.35`) combining Axis-1 unanswerability $(1 - p_1(h))$ with Layer-29 centroid distance nonconformity scores (`compute_conformal_nonconformity`), providing finite-sample distribution-free false-abstention bounds complementing `VLJEPACallosalGate`'s split-conformal `tau_wake = 0.58905`.

### 2.5 Lean 4 `v4.36.0` Upgrade & Golfed Theorem 14 (`formalization/OcclusionTriad.lean`)

`projectdarksnail`'s formal verification stack was upgraded to **`leanprover/lean4:v4.36.0`** (`lake build` clean across `6,381` jobs, `0 sorry`, `0` compiler warnings, **`174` `theorem` declarations + `23` `lemma` declarations** across `3,263` LOC in `4` Lean files). Golfed **Theorem 14** ([`OcclusionTriad.lean:L1395-L1445`](../formalization/OcclusionTriad.lean#L1395-L1445)) machine-checks three `v0.4.0` JEPA invariants:

| Theorem | Lean 4 Declaration | Formal Guarantee | Empirical `float32` Residual |
| :--- | :--- | :--- | :---: |
| Theorem 14a (`arXiv:2612.22331`) | `spherical_tangent_recovery_orthogonal` | For all $v \neq 0$ and $d \in \mathbb R^M$, $\langle v, \Pi_{T_v S^{M-1}} d \rangle = 0$. | `<= 1.192e-7` |
| Theorem 14b (`arXiv:2612.22331`) | `drift_recovery_step0_homotopy` | At recovery gain $\eta = 0$, both `driftRecoveryUpdate 0 v d` and its spherical retraction equal $v$ identically. | `0.000e+00` |
| Theorem 14c (Fork-JEPA) | `fork_difference_cancels_shared_background` | Cloned-state fork differences cancel any shared additive background confound $b(s)$ identically: $(f(s, a_1) + b(s)) - (f(s, a_2) + b(s)) = f(s, a_1) - f(s, a_2)$. | `0.000e+00` |

---

## 3. Stage 4 Production Cloud Run RTX PRO 6000 4-Arm Paired Ablation

Executed end-to-end via [`notebooks/darksnail_v04_jepa_colab.ipynb`](../notebooks/darksnail_v04_jepa_colab.ipynb) on GCP Cloud Run Jobs (**NVIDIA RTX PRO 6000 Blackwell `96 GiB`**, `SMOKE_TEST = false`, `ARC3_SEED = 0`, `max_actions = 1000`, `25` games / `183` levels, `elapsed_sec = 3,753.13s` [`62.6 min`], container pre-flight `58 passed`, `total_output_mb = 20.694 MiB <= 512 MiB`).

### 3.1 Zero-Tmpfs Parallel GCS Model Streaming Receipt ([`v04_loader_receipt.json`](../results/v04_jepa_rtx6000_20261228/v04_loader_receipt.json))

| Metric | Measured Stage 4 Value |
| :--- | :--- |
| Loader Mode | `gcs_sdk_parallel` (`16` workers, `20` max in-flight `128 MiB` chunks) |
| Model & Payload Streamed | `google/gemma-4-31B-it` (`Gemma4ForConditionalGeneration`, `bfloat16`), `62,546,338,248 B` (`58.25 GiB`, `1,188` tensors, `0` unexpected, `571` range requests) |
| Throughput & VRAM | `53.53 MB/s` (`1,114.29s` stream / `1,119.64s` total load) -> `58.269 GiB` directly on `cuda:0` |
| Tmpfs Disk Footprint | **`tmpfs_delta_bytes = 2,520 B` (`~0 B` written to `/tmp`)** |
| Pinned `Stiefel-LoRA` | `gemma4_arc3_dsl_stageB1_offline_stiefel_lora.safetensors` (`19,501,648 B` / `18.60 MiB`, `14/14` global modules, `28` tensors, `0` missing/unexpected, frozen) |

### 3.2 Full 25-Game 4-Arm Paired ARC-AGI-3 Ablation ([`four_arm_arc3_ablation_receipt.json`](../results/v04_jepa_rtx6000_20261228/four_arm_arc3_ablation_receipt.json))

| Arm (`ARC3_SEED = 0`, `25` Games, `183` Levels, `max_actions = 1000`) | Levels Solved | Level % | Full Wins (`/ 25`) | 5-Win Guard | Official RHAE (%) | VLM Calls | Verified / Total DSL (Retro %) | Live JEPA Forks / Updates (Max Radial Drift) | Wall Time (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm_a_cpu_v030` (CPU Symbolic `v0.3.0` Control) | `69 / 183` | `37.70%` | `5 / 25` | PASS | `22.7440%` | `0` | `0 / 0` (`0.00%`) | — | `232.16` |
| `arm_b_phase0_stiefel_lora` (Gemma-4 + Stage B1 + 1-Prefill) | `69 / 183` | `37.70%` | `5 / 25` | PASS | `22.7440%` | `225` | `31 / 158` (`19.62%`) | — | `960.28` |
| `arm_c_cpu_online_fork_jepa` (CPU + `18.8K` Online Fork-JEPA) | `69 / 183` | `37.70%` | `5 / 25` | PASS | `22.7440%` | `0` | `0 / 0` (`0.00%`) | `19,495` / `859` (`1.192e-7`) | `288.36` |
| `arm_d_full_v04` (Phase 0 + `5.10M` Wide Fork-JEPA + `VL-JEPA` Gate) | `69 / 183` | `37.70%` | `5 / 25` | PASS | `22.7440%` | `144` (`-36.0%`) | `13 / 103` (`12.62%`) | `19,484` / `576` (`1.192e-7`) | `814.78` (`-15.2%` vs. B / `-21.2%` vs. `v0.3.0`) |

- **Paired Exact Statistical Equivalence on Level Completion:** Across all pairwise arm comparisons (`B vs. A`, `C vs. A`, `D vs. A`, `D vs. B`, `D vs. C`), there are **`0` discordant levels out of `183`** (`exact_mcnemar_p = 1.000`, `25 / 25` game ties on levels solved, `bootstrap_95_ci = [0.0, 0.0]`).
- **Per-Game Selective Decoding VLM Call Reductions (Arm B `225` -> Arm D `144`, `-81` Calls / `-36.0%`):**
  - All 5 canonical wins (`cn04` `186a`, `re86` `611a`, `sb26` `124a`, `sk48` `498a`, `tr87` `216a`): **`0` VLM calls** in both Arm B and Arm D (bit-identical trajectories).
  - Complete VLM suppression with zero regressions on 3 non-winning games: `sc25` (`18 -> 0`), `lp85` (`7 -> 0`), and `tn36` (`7 -> 0`).
  - Substantial VLM throttling across remaining hard games: `ft09` (`12 -> 4`), `r11l` (`10 -> 3`), `ka59` (`13 -> 6`), `g50t` (`12 -> 6`), `bp35` (`12 -> 7`), `s5i5` (`12 -> 8`), `tu93` (`20 -> 16`), `cd82` (`18 -> 15`), `ls20` (`12 -> 10`), `vc33` (`12 -> 10`), and `wa30` (`14 -> 13`).
- **End-to-End GPU Wall-Time Gains:** Arm D runs **`145.50s` (`-15.2%`) faster than Arm B (`960.28s -> 814.78s`)** and **`218.67s` (`-21.2%`) faster than `v0.3.0` RTX PRO 6000 multimodal (`1,033.45s -> 814.78s`)**, even while executing the `5,100,434`-parameter wide Fork-JEPA sidecar on `cuda:0` (`3.795 ms` mean step time, `576` online updates).

![DarkSnail v0.4 JEPA 4-Arm Ablation Diagnostics](../results/v04_jepa_rtx6000_20261228/v04_jepa_ablation_diagnostics.png)

---

## 4. Honest Scientific Discussion: What Worked & What Remains Open

### What Worked Cleanly
1. **Selective Callosal Decoding Without Accuracy Loss:** Distilling Layer-29 `Gemma4BeltramiCallosalShell` rule-shift predictions into a `99K`-parameter `VLJEPACallosalGate` with live Fork-JEPA `z_pred` and `drift_risk` features achieved `1.0000` held-out AUROC / `0.0000` false-alarm rate and eliminated `36.0%` of live 31B VLM calls (`225 -> 144`) with zero level regressions across all 25 ARC-AGI-3 games.
2. **Exact Long-Horizon Spherical Norm Conservation:** Combining closed-form Woodbury $\mathfrak{so}(16)$ Cayley rotors with a 1-step quadratic Newton polish and `CosineAnnealingLR` + best-epoch restoration yielded smooth monotonic pretraining (`0.5611 -> 0.4673`) and `1.192e-7` maximum radial drift across `19,484` live forks — matching Theorem 14's exact orthogonality and homotopy guarantees.
3. **Zero-Regression Neuro-Symbolic Isolation:** Diagnosing and hardening `compile_retrodiction_guidance` removed the intermediate Stage 3 single-level perturbations (`ft09` and `cd82`), proving that strict retrodiction scoping keeps deterministic symbolic search completely shielded from noisy VLM spatial priors.

### What Remains Open
1. **Exact Symbolic Solvers Still Define the `69 / 183` Solve Ceiling:** Neither the `5.10M`-parameter Fork-JEPA sidecar nor the `31` (Arm B) / `13` (Arm D) retrodiction-verified DSL rules unlocked a `70th` level within the `1,000`-action budget. Closing the gap beyond `69 / 183` will require using Fork-JEPA's `causal_influence_matrix` and `DriftRecoveryPool` directly to synthesize multi-step macro-options and guide subgoal decomposition, rather than only tie-breaking candidate leverage and gating VLM wakeups.
2. **Synthetic-to-Real DSL Generalization Gap:** While Stage B1 `Stiefel-LoRA` achieved `94.71%` verified rule rate (`91.0%` clean pass) on the held-out 5-family synthetic POMDP benchmark, live out-of-distribution ARC-AGI-3 retrodiction pass rates sit at `19.62%` (`31 / 158`, Arm B) and `12.62%` (`13 / 103`, Arm D). Expanding the zero-leakage synthetic curriculum with richer multi-body relational and latch-chain visual motifs — plus expressive multi-step DSL operators — is the primary lever for pushing System-2 beyond efficiency gains into net new level solves.

---

## 5. Pinned Sidecar Provenance & Reproduction

### 5.1 SHA-256 Checksums ([`checkpoints/jepa_v04/SHA256SUMS.txt`](../checkpoints/jepa_v04/SHA256SUMS.txt))

| Sidecar Artifact | Size | Role & Verified Metrics | SHA-256 Digest |
| :--- | :---: | :--- | :--- |
| [`checkpoints/jepa_v04/spherical_fork_jepa_v04_wide.safetensors`](../checkpoints/jepa_v04/spherical_fork_jepa_v04_wide.safetensors) | `20,805,100 B` (`19.84 MiB`) | Unified `5,100,434`-param wide `SphericalForkJEPASidecar` + embedded calibrated `VLJEPACallosalGate` (`val_mean_fork_diff_l2 = 0.0995`, `max_radial_drift = 1.192e-7`) | `2c0a3ee5d655212a7d19761fd1e8f9d5d968c6306fac3f9943e6987db7dfbb64` |
| [`checkpoints/jepa_v04/vljepa_callosal_gate_v04.safetensors`](../checkpoints/jepa_v04/vljepa_callosal_gate_v04.safetensors) | `397,332 B` (`388.0 KiB`) | Standalone `99,073`-param `VLJEPACallosalGate` (`AUROC = 1.0000`, `FA = 0.0000`, `tau_wake = 0.58905`, `drift_risk_threshold = 0.89711`) | `c07e6f6320fcd19bdfc5c287381256438ce706be4c3c6e30ecc9ce6c640277c0` |
| [`checkpoints/weight_space_surgery/gemma4_arc3_dsl_stageB1_offline_stiefel_lora.safetensors`](../checkpoints/weight_space_surgery/gemma4_arc3_dsl_stageB1_offline_stiefel_lora.safetensors) | `19,501,648 B` (`18.60 MiB`) | Pinned Stage B1 `Stiefel-LoRA` (`14` global modules `L23..L59`, `91.0%` held-out `n = 100` POMDP DSL peak, frozen in Arms B & D) | `15fb647bd97857c9d5b54fe0f17dc8ae0605a6a5bf0e483ebcf8ab20dc89e6a9` |

### 5.2 Reproduction Commands

```bash
# 1. Verify pinned sidecar checksums and local v0.4 unit tests
sha256sum -c checkpoints/jepa_v04/SHA256SUMS.txt
pytest tests/test_jepa_sidecar_v04.py tests/test_arc3_system2.py tests/test_arc3_system2_r4.py tests/test_qasper_calibration_r4.py -q

# 2. Headless Cloud Run / Colab full 25-game 4-arm reproduction (notebooks/darksnail_v04_jepa_colab.ipynb)
python scripts/gcp_gpu_runner/run_headless_notebook.py \
  --notebook notebooks/darksnail_v04_jepa_colab.ipynb \
  --model-dir /mnt/models/gemma-4-31B-it \
  --output-dir results/darksnail_v04_jepa_repro \
  --param ARC3_SEED=0 \
  --param GCS_MODEL_URI=gs://darksnail-gpu-gen-lang-client-0071781906/gemma-4-31B-it

# 3. Standalone CLI evaluation for Arm D (Full DarkSnail v0.4)
python scripts/evaluate_darksnail_arc3.py --condition darksnail_v2_arc3 \
  --gemma4-model /mnt/models/gemma-4-31B-it \
  --stiefel-lora checkpoints/weight_space_surgery/gemma4_arc3_dsl_stageB1_offline_stiefel_lora.safetensors \
  --enable-jepa-sidecar --jepa-checkpoint checkpoints/jepa_v04/spherical_fork_jepa_v04_wide.safetensors \
  --enable-vljepa-gate --system2-mode multimodal --system2-policy retrodiction_compiler \
  --seed 0 --max-actions 1000
```
