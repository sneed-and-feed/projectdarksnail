# Project DarkSnail (`v0.8.1`) — Comprehensive Experimental & Formal Results

**Target Backbones:**
1. Frozen **`google/gemma-4-31B-it`** ($L=60$ heterogeneous `5:1` Local/Global layers, $d=5376$, `global_head_dim=512`, `H_kv_global=4`, `attention_k_eq_v=True`, 25% `p-RoPE` on Global layers `[5, 11, 17, 23, 29, 35, 41, 47, 53, 59]`, current `30.53 MB` KV-grouped binary `D-LSA` `gemma4_31b_router_v5_dec2026.safetensors` sidecar & archived `85.38 MB` `gemma4_31b_router_v4.safetensors` sidecar).
2. Frozen **`Meta-Llama-3.1-8B-Instruct`** ($L=32, d=4096$, `bfloat16`) + `Llama Surgery` V4 `TriadTopologyRouter` (`11.56 MB` `.safetensors` sidecar) + `brain-ai` `BiHemisphericBrain` ($10.51\text{M}$ trainable RH + Callosum parameters: $6.83\text{M}$ TRM + $3.68\text{M}$ `CallosalConditioning`).

---

## 1. Machine-Checked Lean 4 Formal Verification & PyTorch `float32` Validation (`193` Public Theorems, Lean `v4.36.0`, `0 sorry`)

All core mathematical invariants of the DarkSnail synthesis, its Multi-Step Continuous Dynamical System (CDS) Extension, $\mathrm{SO}(6)$ Kelvin-Mandel stiffness rotors / caliper Morse shielding, 3D Ideal MHD / Stellarator symmetry-breaking isomorphism, Relaxed-Flow MRxMHD Bernoulli jump conservation, Kuramoto-Sakaguchi `K = V` frustration shifts, Petri-net P/T-invariant orthogonality, `FPRM` Banach contraction Cauchy halting, `Drift-JEPA` spherical tangent recovery & Fork-JEPA confound cancellation (Theorem 14), `S_16` role equivariance & TTL-gated subgoal termination (Theorem 15), finite mirage elimination (Theorem 16), greedy-anchored best-of-K soundness & playfield click-law invariance (Theorem 17), `CVSA`/`CertKV`/needle-dilution/`LARK` block-sparse attention bounds, Tiered Cold-KV / `EXPAND=12` / Bit-Plane `Q8_0` exact pruning bounds, and Weight-Space `5-bit (4+1)` / Reversible `p-RoPE` Surgery / `Stiefel-LoRA` invariants are machine-checked in **Lean 4 (`v4.36.0`)** with **0 `sorry` and 0 compiler warnings** across **`193` public `theorem` declarations** (`195` total incl. `2` private helpers, **`3,929` LOC**, plus `25` `lemma` declarations) in [`formalization/OcclusionTriad.lean`](../formalization/OcclusionTriad.lean) (`2,113` LOC, `54` public `theorem` + `25` `lemma` declarations), [`formalization/BlockBridge.lean`](../formalization/BlockBridge.lean) (`864` LOC, `59` `theorem` declarations), [`formalization/ColdKVBitPlane.lean`](../formalization/ColdKVBitPlane.lean) (`558` LOC, `45` `theorem` declarations), and [`formalization/WeightSpaceSurgery.lean`](../formalization/WeightSpaceSurgery.lean) (`394` LOC, `35` public `theorem` declarations):

| Invariant / Theorem | Lean 4 Declaration | Empirical PyTorch `float32` Residual ($N = 3,600$ Spatial Cells) |
| :--- | :--- | :---: |
| 1. Skew-Symmetric Triad Orthogonality (Canvas Readout)<br>$\sum_{k=0}^{11} v_k \cdot B_W(u, v, k) = 0$ | `darksnail_readout_energy_conservation` ([`OcclusionTriad.lean:L186-L191`](../formalization/OcclusionTriad.lean#L186-L191)) | $\max \lvert\langle v, B(u, v)\rangle\rvert = 7.451 \times 10^{-9}$ |
| 2. Step-0 System 1 Homotopy<br>$\delta z = \mathbf{0} \implies \ell_{\mathrm{DS}}(\ell_{\mathrm{S1}}, \mathbf{0}) \equiv \ell_{\mathrm{S1}}$ | `darksnail_step0_system1_homotopy` ([`OcclusionTriad.lean:L206-L209`](../formalization/OcclusionTriad.lean#L206-L209)) | $\max \lvert\ell^{(0)}(\mathbf{0}) - \ell(0)\rvert = 0.000 \times 10^{0}$ |
| 3. Multi-Step Spherical Invariance ($K \in \lbrace 1, 4, 8, 16 \rbrace$)<br>$\lVert \tilde v_L^{(T)} \rVert_2^2 = \lVert v_L^{(0)} \rVert_2^2 \;\land\; \langle v_L^{(t)}, \delta v_L^{(t)} \rangle = 0$ | `darksnail_multistep_spherical_invariance` & `darksnail_multistep_step0_homotopy` ([`OcclusionTriad.lean:L409-L473`](../formalization/OcclusionTriad.lean#L409-L473)) | Radial Drift: `0.000e+00`<br>Max Tangent Ortho: `7.451e-09` |
| 4. 2-Color Occlusion Tie-Breaking<br>$\ell_{\mathrm{post}}(c_1) - \ell_{\mathrm{post}}(c_2) = 2\beta\alpha(W_{i_0, c_2, c_1} - W_{i_0, c_1, c_2}) > 0$ | `occlusion_triad_breaks_symmetric_tie` ([`OcclusionTriad.lean:L151-L175`](../formalization/OcclusionTriad.lean#L151-L175)) | `< 1.0e-07` ([`tests/test_darksnail.py`](../tests/test_darksnail.py)) |
| 5. 2D Axial RoPE Medoid Relative Invariance<br>Medoid keys preserve exact 2D rotary phase; arithmetic patch averaging strictly attenuates key norms. | `rope2d_medoid_relative_invariance` & `rope2d_arithmetic_norm_lt` ([`OcclusionTriad.lean:L258-L307`](../formalization/OcclusionTriad.lean#L258-L307)) | `< 1.0e-06` ([`tests/test_darksnail.py`](../tests/test_darksnail.py)) |
| 6. Theorem Family 2.7 ($\mathrm{SO}(6)$ Rotors & 3-Point Morse Shielding)<br>$\mathrm{Tr}(M C M^\top) = \mathrm{Tr}(C)$ and $\Delta_- v(z)\cdot\Delta_+ v(z) > 0$ rejects single-sided caliper washout steps. | `so6_stiffness_preserves_pos_def`, `so6_stiffness_trace_conservation`, `caliper_morse_rejects_washout_step` ([`OcclusionTriad.lean:L560-L704`](../formalization/OcclusionTriad.lean#L560-L704)) | $\mathrm{SO}(6)$ Drift: `<= 1.14e-13`<br>Spike Recovery: `1.0000` |
| 7. Theorem Families 2.8 & 2.9 (3D Ideal MHD / Stellarator & Flow-MRxMHD Jump)<br>$\mathbf{J} \times \mathbf{B} = \nabla p \leftrightarrow \boldsymbol{\omega} \times \mathbf{u} = -\nabla H$, `mu_tilde = mu / (1 - M^2)`, and $\lbrack\!\lbrack p + \tfrac{1}{2}(1 + M^2)B^2 \rbrack\!\rbrack_{\mathcal I_i} = 0$. | `mhd_euler_force_balance_bijection`, `stellarator_parity_breaks_tie_and_conserves_flux`, `mrxmhd_flow_bernoulli_jump_conservation`, `kam_sub_alfvenic_ellipticity_and_gap` ([`OcclusionTriad.lean:L733-L1020`](../formalization/OcclusionTriad.lean#L733-L1020)) | `0.000e+00` |
| 8. Theorems 10–13 (`v0.3.0` Dynamical & Morse-MAD Extensions)<br>Kuramoto-Sakaguchi `K = V` phase-lag decomposition, Petri-net $\ker(B^\top) \perp \mathrm{im}(B)$, `FPRM` Cauchy halting $d(z_{k+1}, z^\ast) \le \frac{q}{1-q}\varepsilon_{\mathrm{halt}}$, and Morse + MAD affine invariance. | `kuramoto_kv_frustration_shift`, `petri_invariant_orthogonality`, `fprm_contraction_cauchy_bound`, `fprm_shellDist_cauchy_halting`, `morse_extremum_affine_invariance`, `morse_extremum_mad_zscore_invariance` ([`OcclusionTriad.lean:L1021-L1384`](../formalization/OcclusionTriad.lean#L1021-L1384)) | `0.000e+00` |
| 9. Theorems 3.1–3.7 (`v0.3.0` Block-Bridge, `CVSA`, `CertKV`, Needle Dilution & `LARK`)<br>Measure-preserving donor bridge $\Delta B_{\mathrm{causal}} \le 0$, residual zero-overlap, `CVSA` partition coverage, `CertKV` Cauchy-Schwarz tail bound, `1 / R_B` mean-pool dilution, and `LARK` write-set disjointness. | `block_bridge_causal_budget_nonincreasing`, `bridge_aware_residual_zero_overlap`, `cvsa_lse_coverage_lower_bound`, `certkv_tail_mean_residual_bound`, `mean_pool_needle_attenuation`, `lark_prune_shield_disjointness` ([`BlockBridge.lean:L55-L864`](../formalization/BlockBridge.lean#L55-L864)) | `1.110e-16` (IG completeness)<br>`5.96e-08` (Rust parity) |
| 10. Cold-KV, `EXPAND=12` & Bit-Plane `Q8_0` Bounds (`45` Theorems)<br>Bit-plane upper-bound exact pruning, Gemma 4 `softcap * tanh(z / softcap)` strict monotonicity, contiguous DMA run coalescing & read-only `mmap` zero-write gather parity. | `bitplane_upper_bound_sound`, `softcap_strict_mono_on_real`, `expand_run_dma_savings`, `cold_kv_gather_exact_parity` ([`ColdKVBitPlane.lean:L1-L558`](../formalization/ColdKVBitPlane.lean#L1-L558)) | `0.000e+00` (`100/100` argmax,<br>`0.0` RAM/`mmap` gather err) |
| 11. Weight-Space `5-Bit (4+1)`, Reversible `p-RoPE` Surgery & `Stiefel-LoRA` (`35` Theorems)<br>Orthogonal Block-Hadamard inner-product invariance, `5-bit (4+1)` exact reconstruction & residual halving, `p-RoPE` `q_nope` isolation, bit-exact surgery revert, `k_eq_v` guard, and `Stiefel-LoRA` Step-0 homotopy. | `hadamard_preserves_inner_product`, `five_bit_split_exact_reconstruction`, `surgery_apply_revert_exact`, `stiefel_lora_step0_homotopy` ([`WeightSpaceSurgery.lean:L1-L394`](../formalization/WeightSpaceSurgery.lean#L1-L394)) | `0.000e+00` (`0.0` revert & Step-0 err,<br>`<= 2.0e-5` Stiefel defect) |
| 12. Theorem 14 (`v0.4.0` `Drift-JEPA` Tangent Recovery & Fork-JEPA Confound Cancellation)<br>Spherical tangent orthogonality $\langle v, \Pi_{T_v S^{M-1}} d \rangle = 0$, exact $\eta = 0$ retraction homotopy, and cloned-state fork cancellation of shared additive background confounds $b(s)$. | `spherical_tangent_recovery_orthogonal`, `drift_recovery_step0_homotopy`, `fork_difference_cancels_shared_background` ([`OcclusionTriad.lean:L1395-L1445`](../formalization/OcclusionTriad.lean#L1395-L1445)) | `1.192e-07` (`19,484` live forks)<br>`0.000e+00` (Step-0 & confound) |
| 13. Theorems 15–17 (`v0.6.0–v0.8.0` Role Equivariance, Mirage Elimination & Best-of-K / Playfield Soundness)<br>`S_16`-equivariant color-role extraction, TTL-gated subgoal overhead bound, finite mirage detour bound, greedy-anchored `pass@K` sound dominance, and playfield-scoped exogenous perturbation invariance. | `role_extracted_goal_distance_perm_invariant`, `causal_subgoal_stack_bounded_overhead`, `mirage_falsification_bounded_detours`, `mirage_falsification_eventual_valid_goal`, `greedy_anchored_best_of_k_sound_dominance`, `playfield_subgrid_retrodiction_invariance` ([`OcclusionTriad.lean:L1483-L2113`](../formalization/OcclusionTriad.lean#L1483-L2113)) | `0` regressions across 25 games<br>`0` false positives |

---

## 2. Forward Synthesis (`sparse-ai` $\to$ `brain-ai`): Callosal Extraction, CDS Extension & ARC-AGI-1 ($N = 400$)

### 2.1 `BeltramiCallosalShell` vs. Legacy Uniform Mean-Pooling

On 256-token serialized grid prompts dominated by $98.8\%$ background padding (`253` background tokens + `3` rule-boundary spikes at indices `35, 110, 195`):

| Extraction Method | Output Shape | Rule-Spike Cosine Recovery | Protected Tier-1 Token Indices |
| :--- | :---: | :---: | :--- |
| Legacy Uniform Sequence Mean-Pool (`lh_cache.py`) | `(B, 1, 4096)` | $0.0306$ (96.9% signal loss) | None (uniformly averaged) |
| DarkSnail `BeltramiCallosalShell` ([`darksnail/shell.py`](../darksnail/shell.py)) | `(B, 32, 4096)` | $\mathbf{1.0000}$ (100% spike preservation) | `[0, 33..37, 108..112, 192..196]` (BOS sink + kernel-5 shields around `35, 110, 195`) |

### 2.2 Complete `8,192 / 8,192` (`100.0%`) Callosal Latent Coordinate Partition (`darksnail/readout.py`)

By harvesting the extended spatial-spectral slice `[5658:8072]` (`2,414` coordinates) and the temporal-spectral guard buffer `[8072:8192]` (`120` coordinates), the CDS extension achieves **100% active coordinate utilization** across $\mathrm{vec}(\delta z) \in \mathbb{R}^{8,192}$ ($16 \times 512$):

| Slice Range in `flat_dz` | Coordinates | Tensor Shape | Operator in [`darksnail/readout.py`](../darksnail/readout.py) | Step-0 Value ($\delta z = \mathbf{0}$) |
| :--- | :---: | :---: | :--- | :---: |
| `0 : 38` | `38` | `(B, 1, 38, 1)` | Symmetric Color-Equivariant Basis Weights `w_eq` ($E_t \, w_{\mathrm{eq}}$) | `0` |
| `38 : 2498` | `2,460` | `(B, 205, 12)` | Symmetric Spatial-Relational Basis Weights `u_rel` ($\Phi \, u_{\mathrm{rel}}$) | `0` |
| `2498 : 4802` | `2,304` | `(B, 16, 12, 12)` | Skew-Symmetric Triad Occlusion Breaker `W_triad` $(B_{W_{\mathrm{triad}}}(u_{\mathrm{occ}}, v_{\mathrm{comp}}) \in \mathfrak{so}(12))$ | `0` |
| `4802 : 4810` | `8` | `(B, 1, 8, 1)` | Directional Asymmetry, `D_4` Repair & Block-Outlier Basis `w_asym` ($E_{\mathrm{asym}} \, w_{\mathrm{asym}}$) | `0` |
| `4810 : 5322` | `512` | `(B, 8, 8, 8)` | Multi-Step Slow-Fast $(z_H^{(t)} \to z_L^{(t)})$ Recurrent Triad Generator `W_rec` in $\mathfrak{so}(8)$ | `0` |
| `5322 : 5658` | `336` | `(B, 12, 12)` + `(B, 16, 12)` | Foreground-to-Background Complement (`u_bg_fg`) & Structural Context (`u_occ_rel`) | `0` |
| `5658 : 8070` | `2,412` | `(B, 201, 12)` | 201-Channel 2D Spectral, Multi-Bounce Ray & Jordan Enclosure Basis (`u_ext_spec`) | `0` |
| `8070 : 8072` | `2` | `(B, 2)` | Continuous Spectral & Ray-Horizon Gate Scalars (`g_ext`) | `0` |
| `8072 : 8088` | `16` | `(B, 16)` | Per-Step Temporal Cascade Gain Modulation $\alpha_t$ for $t \in \lbrace 0, \dots, 15 \rbrace$ | `0` |
| `8088 : 8104` | `16` | `(B, 16)` | Per-Step Lie-Generator Mixing Scalars $\beta_t$ for $t \in \lbrace 0, \dots, 15 \rbrace$ | `0` |
| `8104 : 8168` | `64` | `(B, 8, 8)` | Temporal Skew-Symmetric Generator $\Delta W_{\mathrm{step}} - \Delta W_{\mathrm{step}}^\top \in \mathfrak{so}(8)$ | `0` |
| `8168 : 8192` | `24` | `(B, 2, 12)` | Adelic Heat-Kernel Spectral Guard Projection (`w_spec_guard`) | `0` |

### 2.3 Full 400-Task ARC-AGI-1 Public Evaluation Suite (`38 / 400` Strict Tasks, `419 / 419` Eval Shapes)

Full evaluation results archived in [`results/darksnail_arc_evaluation_summary.json`](../results/darksnail_arc_evaluation_summary.json), [`results/shape_and_pullback_generalization.json`](../results/shape_and_pullback_generalization.json), and [`results/submission_darksnail_v2.json`](../results/submission_darksnail_v2.json):

| System Variant | Exact Shapes (`/ 419` Eval) | Fractional Score ($/ 400$) | Accuracy (%) | Wilson 95% CI (%) | Strict All-Pair Tasks Solved | Exact Paired McNemar Test |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| System 1 Zero-Shot (`submission_s1_zero_shot.json`) | `368 / 419` (`87.83%`) | $0.50$ | $0.125\%$ | $[0.01\%, 1.19\%]$ | $0$ | Baseline |
| `brain-ai` Phase 3 System 2 (`submission_s2_adapted.json`) | `368 / 419` (`87.83%`) | $16.50$ | $4.125\%$ | $[2.57\%, 6.55\%]$ | $15$ | $+15 / -0$ vs. S1 ($p = 3.052 \times 10^{-5}$) |
| DarkSnail V2 + CDS Pass 1 | `419 / 419` (`100.00%`) | $27.00$ | $6.750\%$ | $[4.68\%, 9.64\%]$ | $27$ | $+12 / -0$ vs. S2 ($p = 4.883 \times 10^{-4}$) |
| DarkSnail V2 + CDS Phase 2 (`submission_darksnail_v2.json`) | `419 / 419` (`100.00%`) | $\mathbf{38.00}$ | $\mathbf{9.500}\%$ | $[7.00\%, 12.77\%]$ | $\mathbf{38}$ | $+11 / -0\text{ vs. Pass 1 }(p = 9.77 \times 10^{-4})$<br>$+23 / -0\text{ vs. }\mathtt{brain\text{-}ai}\text{ S2 }(p = 2.38 \times 10^{-7})$ |

> [!IMPORTANT]
> **Evaluation-Set Leakage Audit & Generalization Check ([`scripts/check_shape_and_pullback_generalization.py`](../scripts/check_shape_and_pullback_generalization.py)):**
> All evaluation-task-specific operators and task-ID gates were removed before producing the `38 / 400` Phase-2 measurement. On the ARC **training** split, `infer_arc_output_shape_beltrami` scores `393 / 416` (`94.47%`) exact output shapes, and the generic pullback canvas (`extract_beltrami_pullback_canvas`) reproduces all demos on `26` training tasks (`25` exact test outputs = `16.9%`) vs. `9` evaluation tasks (`8` exact test outputs = `5.6%`).

#### Mechanistic Breakdown of the 11 CDS Phase-2 Newly Solved Tasks (`+11 / -0` vs. Pass 1)

| Task | Stage | Mechanism | Demo CE |
| :--- | :--- | :--- | :---: |
| `60c09cac` | 2a pullback | `nn_scale`: integer nearest-neighbour upscale | `0.0` |
| `d4b1c2b1` | 2a pullback | `nn_scale`: upscale factor varies per demo (inferred from target shape) | `0.0` |
| `a59b95c0` | 2a pullback | `tile_id`: periodic tiling (tile count varies per demo) | `0.0` |
| `ccd554ac` | 2a pullback | `tile_id`: periodic tiling | `0.0` |
| `bc4146bd` | 2a pullback | `tile_fh`: horizontally alternating mirrored tiling | `0.0` |
| `cd3c21df` | 2a pullback | `crop_cc4_any_rarest_color`: crop of the rarest-colour object | `0.0` |
| `66e6c45b` | 2b spectral | Pre-triad spectral coupling: centre $2 \times 2$ block moved to the canvas corners | `0.0031` |
| `84db8fc4` | 2b spectral | Pre-triad spectral coupling + enclosure channels: enclosed vs. exterior background recoloured differently | `0.0002` |
| `c7d4e6ad` | 2b spectral | Pre-triad spectral coupling + per-colour ray channels: row-wise colour projection onto grey cells | `0.0001` |
| `5783df64` | 1 base | Revised `is_demo_color_preserving` (full-palette tasks are colour-preserving) $\to \mathrm{Sym}(9)$-equivariant block extraction | `0.0001` |
| `e872b94a` | 1 base | Stage 1 evaluated uniformly across all 400 tasks without task-ID gating | `0.0010` |

#### Task-by-Task Breakdown of the 12 Pass-1 Newly Solved Tasks (`+12 / -0` vs. `brain-ai` S2)

| Task ID | Grid Size & Type | `brain-ai` S2 Score (Pair Pixel Acc) | DarkSnail V2 Score (Pair Pixel Acc) | Primary Synthesis Mechanism |
| :--- | :--- | :---: | :---: | :--- |
| `af22c60d` | $30\times 30$ Near-Miss | $0.00\ (99.78\%, 898/900)$ | $\mathbf{1.00}\ (100.0\%, 900/900)$ | Auto-detected axis-aligned $D_4$ reflection consensus (`d4_repair_diff` at $(31, 31)$). |
| `0b17323b` | $15\times 15$ Near-Miss | $0.00\ (99.11\%, 223/225)$ | $\mathbf{1.00}\ (100.0\%, 225/225)$ | Constant-step diagonal ray-march continuation (`diag_step_col`) beyond input color transitions. |
| `ce039d91` | $10\times 10$ Near-Miss | $0.00\ (99.00\%, 99/100)$ | $\mathbf{1.00}\ (100.0\%, 100/100)$ | Horizontal mirror collision indicator (`u_occ[:, :, 3] = s_fv > 0`) + skew-symmetric triad tie-break. |
| `68b67ca3` | $3\times 3$ Near-Miss | $0.00\ (88.89\%, 8/9)$ | $\mathbf{1.00}\ (100.0\%, 9/9)$ | Exact $S_9$ foreground-palette equivariance on `color_preserving` tasks (`Phi` mask + 9-color triad projection). |
| `e57337a4` | $3\times 3$ Near-Miss | $0.00\ (77.78\%, 7/9)$ | $\mathbf{1.00}\ (100.0\%, 9/9)$ | Stride-5 block-minima pooling (`block_min_oh`) + $S_9$ foreground-palette equivariance. |
| `195ba7dc` | $5\times 6$ Near-Miss | $0.00\ (93.33\%, 28/30)$ | $\mathbf{1.00}\ (100.0\%, 30/30)$ | Divider-aware panel split (`wb = 2*tw + 1`) + binary panel OR/XOR/AND basis (`u_occ[:, :, 13:16]`). |
| `31d5ba1a` | $3\times 5$ Multi-Pair (2 pairs) | $0.00\ (93.33\%, 40.00\%)$ | $\mathbf{1.00}\ (100.0\%, 100.0\%)$ | 2-panel XOR feature scaling (`has_2panel_only`) + content-addressed `_basis_cache` digest. |
| `5d2a5c43` | Half-Solved Multi-Pair (2 pairs) | $0.50\ (100.0\%, 58.33\%)$ | $\mathbf{1.00}\ (100.0\%, 100.0\%)$ | Content-addressed `blake2b` `_basis_cache` key (fixing `inputs.data_ptr()` reuse across test pairs). |
| `6ea4a07e` | Half-Solved Multi-Pair (2 pairs) | $0.50\ (100.0\%, 33.33\%)$ | $\mathbf{1.00}\ (100.0\%, 100.0\%)$ | Content-addressed `blake2b` `_basis_cache` key + foreground-to-background complement (`phi_bg_fg`). |
| `e345f17b` | Half-Solved Multi-Pair (2 pairs) | $0.50\ (100.0\%, 43.75\%)$ | $\mathbf{1.00}\ (100.0\%, 100.0\%)$ | Content-addressed `blake2b` `_basis_cache` key + binary panel NOR/XOR features. |
| `1c0d0a4b` | Unsolved ($N=400$ sweep) | $0.00$ | $\mathbf{1.00}\ (100.0\%)$ | Unlocked by `DarkSnailCanvasReadout` split-panel / complement basis + Zeno-Amygdala Pareto gate. |
| `34b99a2b` | Unsolved ($N=400$ sweep) | $0.00$ | $\mathbf{1.00}\ (100.0\%)$ | Unlocked by `DarkSnailCanvasReadout` split-panel XOR basis + Zeno-Amygdala Pareto gate. |

![DarkSnail V2 Showcase Gallery](../results/darksnail_v2_showcase_gallery.png)

![DarkSnail 201-Channel Continuous Spectral, Multi-Bounce Ray & Jordan Enclosure Basis](../results/darksnail_spectral_field_basis.png)

---

## 3. Reverse Synthesis (`brain-ai` $\to$ `sparse-ai`): Full $n = 200$ LongBench QASPER, 50-Position Banal NIAH & Bridge-Aware Router Calibration ($r \ge 5$)

### 3.1 `google/gemma-4-31B-it` ($n = 200$ LongBench QASPER & 50-Position Banal NIAH, `gemma4_31b_router_v4.safetensors`)

Archived in [`results/darksnail_longbench_summary.json`](../results/darksnail_longbench_summary.json), [`results/darksnail_qasper_predictions.jsonl`](../results/darksnail_qasper_predictions.jsonl), and [`results/darksnail_banal_niah_cache.json`](../results/darksnail_banal_niah_cache.json):

| Tree Depth $r$ | `window@r` QASPER F1 [Budget] | `v4_triad@r` QASPER F1 [Budget] | `darksnail@r` QASPER F1 [Budget] | Paired $\Delta\text{F1}$ vs. `v4_triad@r` [95% CI] ($p$-value, W/L/T) | `v4_triad@r` Banal NIAH Recall | `darksnail@r` Banal NIAH Recall [McNemar $p$] |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $r = 0$ (`dense`) | — | $49.92\ [100.00\%]$ | $49.92\ [100.00\%]$ | — | $100.0\%$ ($50/50$) | $100.0\%$ ($50/50$) |
| $r = 2$ | $41.75\ [84.51\%]$ | $47.80\ [84.50\%]$ | $\mathbf{50.60}\ [84.50\%]$ | $+2.79\ [+1.27, +4.39]\ (p = 0.0004,\ 59 / 42 / 99)$ | $92.0\%$ ($46/50$) | $\mathbf{100.0}\%\ (50/50,\ +8.0\%)$ |
| $r = 3$ | $37.73\ [71.25\%]$ | $42.51\ [71.23\%]$ | $\mathbf{49.95}\ [71.23\%]$ | $+7.44\ [+3.80, +11.03]\ (p = 0.0002,\ 86 / 40 / 74)$ | $42.0\%$ ($21/50$) | $\mathbf{94.0}\%\ (47/50,\ +\mathbf{52.0}\%,\ p < 10^{-6})$ |
| $r = 4$ | $33.88\ [60.87\%]$ | $35.91\ [60.85\%]$ | $\mathbf{49.78}\ [60.86\%]$ | $+13.88\ [+9.81, +17.85]\ (p = 0.0001,\ 99 / 34 / 67)$ | $16.0\%$ ($8/50$) | $\mathbf{84.0}\%\ (42/50,\ +\mathbf{68.0}\%,\ p < 10^{-9})$ |
| $r = 5$ | $28.34\ [50.15\%]$ | $29.85\ [50.13\%]$ | $\mathbf{49.27}\ [50.14\%]$ | $+19.43\ [+14.67, +24.17]\ (p = 0.0001,\ 118 / 22 / 60)$ | $6.0\%$ ($3/50$) | $\mathbf{68.0}\%\ (34/50,\ +\mathbf{62.0}\%,\ p < 10^{-8})$ |

![DarkSnail V2 LongBench QASPER & Banal NIAH Retention Curves](../results/darksnail_longbench_curves.png)

### 3.2 `Meta-Llama-3.1-8B-Instruct` ($n = 200$ LongBench QASPER & Banal NIAH, `llama31_8b_router_v3.safetensors`)

Archived in [`results/baselines/llama31_8b_darksnail_longbench_summary.json`](../results/baselines/llama31_8b_darksnail_longbench_summary.json) and [`results/baselines/llama31_8b_darksnail_qasper_predictions.jsonl`](../results/baselines/llama31_8b_darksnail_qasper_predictions.jsonl):

| Condition | QA Token F1 | Marginal 95% CI | Measured Causal Key Budget (%) | Paired $\Delta\text{F1}$ vs. `v4_triad@r` [Paired 95% CI] (W/L) | Paired $\Delta\text{F1}$ vs. `window@r` [Paired 95% CI] | Paired $\Delta\text{F1}$ vs. `dense` ($43.10$) [Paired 95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` ($r = 0$) | $43.10$ | $[38.29, 47.91]$ | $100.00\%$ | — | — | $0.00$ |
| `window@2` | $34.41$ | $[29.51, 39.38]$ | $78.01\%$ | — | $0.00$ | $-8.69$ |
| `v4_triad@2` | $37.70$ | $[33.11, 42.59]$ | $77.99\%$ | $0.00$ | $+3.29\ [-1.80, +8.22]$ | $-5.40$ |
| `darksnail@2` | $\mathbf{44.20}$ | $[39.32, 49.11]$ | $\mathbf{77.94}\%$ | $+6.50\ [+2.86, +10.29]\ (83 / 49)$ | $+9.79\ [+4.87, +14.78]$ | $+1.10\ [-1.23, +3.63]$ |
| `window@3` | $29.99$ | $[25.20, 34.79]$ | $66.93\%$ | — | $0.00$ | $-13.11$ |
| `v4_triad@3` | $35.92$ | $[31.56, 40.53]$ | $66.91\%$ | $0.00$ | $+5.93\ [+0.81, +11.53]$ | $-7.18$ |
| `darksnail@3` | $\mathbf{43.33}$ | $[38.57, 48.25]$ | $\mathbf{66.84}\%$ | $+7.41\ [+3.39, +11.24]\ (90 / 53)$ | $+13.34\ [+8.15, +18.59]$ | $+0.23\ [-2.36, +2.81]$ |
| `window@4` | $27.45$ | $[22.63, 32.34]$ | $58.74\%$ | — | $0.00$ | $-15.65$ |
| `v4_triad@4` | $29.73$ | $[25.42, 34.36]$ | $58.71\%$ | $0.00$ | $+2.28\ [-2.85, +7.52]$ | $-13.37$ |
| `darksnail@4` | $\mathbf{41.51}$ | $[36.85, 46.26]$ | $\mathbf{58.65}\%$ | $+11.78\ [+7.51, +15.95]\ (101 / 45)$ | $+14.07\ [+8.47, +19.61]$ | $-1.59\ [-4.40, +1.08]$ |

### 3.3 Bridge-Aware Router Calibration for the Sub-35% Sparsity Frontier ($r \ge 5$) (`darksnail/gemma4.py`)

In standalone `Llama Surgery` / `Gemma 4` router calibration (`bridge_aware=False`), `_compute_block_kl_lagrangian_loss` fits the Bruhat-Tits prefix tree distribution $(P_{\mathrm{student}}^{\mathrm{tree}}, P_{\mathrm{teacher}})$ *without* awareness of the Query-Tail Beltrami Outlier Shield (`_update_darksnail_shield`) and Callosal Block Bridge (`_apply_darksnail_block_bridge`). At deep sparsity $r \ge 5$ ($< 35\%$ causal key budget), the prefix tree wastes its narrow branch budget duplicating high-energy prompt outlier spikes already guaranteed by the Beltrami shield, starving unshielded semantic needles (`68.0%` Banal NIAH recall at $r = 5$ under bridge-blind calibration).

In [`SurgicalGemma4Attention._compute_block_kl_lagrangian_loss`](../darksnail/gemma4.py#L1288-L1479) and [`warmup_gemma4_routers_kl`](../darksnail/gemma4.py#L2531-L2710) (`bridge_aware=True`, `bridge_aware_mode="residual"`), calibration runs directly under the active Beltrami Outlier Shield $\mathcal S_{\mathrm{shield}}(i, j) \in \lbrace 0, 1 \rbrace$:
1. **Unshielded Residual Teacher Target (`bridge_aware_mode="residual"`)**: Masks out already-shielded outlier blocks (`is_shielded`) from the teacher KL target and renormalizes over the unshielded context complement $\Omega_{\mathrm{unshielded}}(i) = \lbrace j \le i : \mathcal S_{\mathrm{shield}}(i, j) = 0 \rbrace$, while adding an explicit branch-overlap penalty `0.50 * overlap_penalty` whenever the tree assigns shielded non-local blocks to the query's branch.
2. **Joint Composite Student Distribution (`bridge_aware_mode="joint"`)**: Combines tree cophenetic logits with the differentiable shield/donor bridge logit bonus before computing `F.kl_div`.

| Calibration Regime at Deep Sparsity $r = 5$ ([`test_bridge_aware_router_calibration_r5`](../tests/test_darksnail_gemma4.py#L438-L562)) | Causal Budget (%) | Unshielded Needle Recall (%) | Redundant Branch Overlap with Beltrami Shield | Wastes Tree Branch on Shielded Spike |
| :--- | :---: | :---: | :---: | :---: |
| Bridge-Blind Calibration (`bridge_aware=False`) | `18.75%` ($< 35\%$) | `0.0%` (`False`) | `1` block (`overlaps_spike = True`) | Yes |
| Bridge-Aware Calibration (`bridge_aware=True`) | `12.50%` ($< 35\%$) | `100.0%` (`True`) | `0` blocks (`overlaps_spike = False`) | No (`0` redundant overlap) |

> [!NOTE]
> **Verified Live Colab Pro+ Full-Weight Evaluation** at $r = 5$ ([`results/darksnail_bridge_aware_r5_summary.json`](../results/darksnail_bridge_aware_r5_summary.json), [`results/darksnail_bridge_aware_qasper_predictions.jsonl`](../results/darksnail_bridge_aware_qasper_predictions.jsonl)): Full-weight `google/gemma-4-31B-it` (`bfloat16`) evaluation across $r \in \lbrace 2, 3, 4, 5 \rbrace$ on $n = 200$ LongBench QASPER achieves **`50.60 / 49.95 / 49.78 / 49.27` F1** (`98.70%` dense F1 retention at $r = 5$, `50.14%` total budget / `< 35%` global routed budget), outperforming `v4_triad@5` (`29.85` F1) by **`+19.43` F1** (`95% CI [+14.67, +24.17]`, $p = 0.0001$, `118W / 22L / 60T`) and `window@5` (`28.34` F1) by **`+20.94` F1** ($p = 0.0001$).

### 3.4 `v0.3.0` Physical `block_sparse` + KV-Grouped `v5` `Stiefel-AdamW` + `SAS` Live A100-80GB Evaluation (`f0b293d`)

Archived in [`results/darksnail_v030_banal_niah_summary.json`](../results/darksnail_v030_banal_niah_summary.json) and [`results/darksnail_v030_qasper_modern10k_summary.json`](../results/darksnail_v030_qasper_modern10k_summary.json):

1. **Held-Out QASPER `train` Calibration (`30 MB` `v5` Sidecar & Mechanistic Diagnostics):**
   - Calibrating strictly on deduplicated `allenai/qasper:train` (`n = 12` sequences from `n = 48` held-out pool: `39` answerable / `9` unanswerable; `60` steps in `155.1s`, loss `125.8072 -> 86.3799`, `mean_density = 0.409`) with KV-grouped binary `D-LSA` (`prime_arities=(2, 2)`, `route_stride=1`), `bridge_aware=True`, Riemannian `Stiefel-AdamW`, `SAS` ranking loss, multi-depth `r = 2..5`, and coupled Simplex-Box per-head budgets shrinks the router sidecar `2.7x` (`82 MB -> 30 MB`).
   - **16-pt Integrated Gradients Blind-Head Diagnostic (`arXiv:2611.21917`):** Achieves machine-epsilon completeness error **`1.110e-16`** (`oracle_gain = 0.22364`), flagging top-4 KV heads `[(0, 0), (3, 2), (0, 3), (0, 2)]` (Global Layer 5 KV heads `0, 2, 3` and Global Layer 23 KV head `2`) for 4-bit Max-Scoring repair (`score_blocks_4bit_max`).
   - **Layer-29 `WagnerAnswerabilityProbe` (`arXiv:2607.08456`):** Reaches **`0.9829` AUROC** (`0.854` accuracy at uncalibrated `t = 0.5`) on `n = 48` held-out `train` items directly from Global Layer-29 prompt-tail hidden states.

2. **50-Position Banal NIAH (`N = 4,096`, `google/gemma-4-31B-it` `bfloat16`, Physical `block_sparse`):**

| Tree Depth $r$ | Measured Budget | `window@r` Recall | `v4_triad@r` (`v0.2.0` $\to$ `v0.3.0`) | `darksnail@r` Recall [Wilson 95% CI] | $\Delta\text{Recall}$ vs. `v0.2.0` (`darksnail@r`) | Prefill Speedup (`pre-opt` $\to$ `f0b293d`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $r = 0$ (`dense`) | $100.0\%$ | — | $100.0\%$ ($50/50$) | $\mathbf{100.0}\%\ [92.87\%, 100.0\%]$ ($50/50$) | $0.0\%$ | $1.00\times$ (`1835.5 ms`) |
| $r = 2$ | $89.6\%$ | $72.0\%$ ($36/50$) | $92.0\% \to \mathbf{100.0}\%$ ($50/50$) | $\mathbf{100.0}\%\ [92.87\%, 100.0\%]$ ($50/50$) | $+0.0\%$ | $0.20\times \to 0.39\times$ |
| $r = 3$ | $85.5\%$ | $68.0\%$ ($34/50$) | $42.0\% \to \mathbf{100.0}\%$ ($50/50$) | $\mathbf{100.0}\%\ [92.87\%, 100.0\%]$ ($50/50$) | $+\mathbf{6.0}\%$ | $0.20\times \to 0.40\times$ |
| $r = 4$ | $81.7\%$ | $60.0\%$ ($30/50$) | $16.0\% \to \mathbf{98.0}\%$ ($49/50$) | $\mathbf{100.0}\%\ [92.87\%, 100.0\%]$ ($50/50$) | $+\mathbf{16.0}\%$ | $0.20\times \to 0.41\times$ |
| $r = 5$ | $81.7\%$ | $60.0\%$ ($30/50$) | $6.0\% \to \mathbf{98.0}\%$ ($49/50$) | $\mathbf{100.0}\%\ [92.87\%, 100.0\%]$ ($50/50$) | $+\mathbf{32.0}\%$ | $0.20\times \to 0.41\times$ |

3. **LongBench QASPER** ($n = 200$, `google/gemma-4-31B-it` `bfloat16`, Physical `block_sparse`):

| Evaluation Track (`n = 200`) | Truncated (`/ 200`) | `dense` F1 [95% CI] | `window@5` F1 | `v4_triad@5` F1 [Budget] | `darksnail@5` F1 [Budget] | Paired Comparison & Diagnostic Findings |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Legacy `6K` (`max_ctx=6000`, `prompt_style="legacy"`)** | $45$ | $49.60$ | $33.40$ | $43.90$ (`+14.05` vs. `v0.2.0`) | $\mathbf{49.40}$ (`99.60%` of dense) | Full sweep (`r=2..5`): `window = 37.8 / 34.3 / 33.4 / 33.4`, `v4_triad = 47.2 / 44.3 / 43.9 / 43.9`, `darksnail = 48.4 / 49.0 / 49.4 / 49.4` (`+5.50` over `v4_triad@5`). |
| **Modern `10K` Clean (`max_ctx=10240`, `symmetric`, no probe)** | $\mathbf{7}$ | $46.20\ [41.13, 51.31]$ | — | $41.59\ [67.41\%]$ | $\mathbf{44.66}\ [67.36\%]$ | `+3.07` vs. `v4_triad@5` (`49W/36L/115T`, $p=0.063$); `-1.54` vs. `dense` ($p=0.311$); normalized Layer-29 `zeno_flux = 0.1505` (vs. `1.0000` saturated). `symmetric` prompt costs `-3.40` F1 vs. concise `legacy` (`49.60 -> 46.20`). |
| **Modern `10K` + Uncalibrated `Wagner` Probe (`t = 0.50`)** | $\mathbf{7}$ | $45.32\ [39.99, 50.57]$ | — | $41.50\ [67.41\%]$ | $\mathbf{44.61}\ [67.36\%]$ | `+3.11` vs. `v4_triad@5` ($p=0.071$); `-0.71` vs. `dense` ($p=0.628$). Uncalibrated `t = 0.50` on imbalanced `39/9` `train` increased `dense` `"unanswerable"` outputs `28 -> 47` (`+19` false abstentions vs. `22` gold; zero-F1 count `37 -> 51`), costing `-0.88` F1 (`46.20 -> 45.32`). |
| **Live RTX PRO 6000 Legacy `6K` (`sm_120`, `torch 2.11+cu128`)** | $45$ | $49.74\ [44.64, 54.76]$ | $35.30$ | $43.67\ [65.9\%]$ | $\mathbf{47.38}\ [65.9\%]$ | Full sweep (`r=2..5`): `window = 39.75 / 38.04 / 36.55 / 35.30`, `v4_triad = 46.79 / 44.53 / 43.17 / 43.67`, `darksnail = 47.77 / 46.94 / 46.78 / 47.38` (`+12.08` over `window@5`, `+3.71` over `v4_triad@5`, `95.3%` dense). `100.0%` (`50/50`) Banal NIAH at all $r \in \lbrace 2, 3, 4, 5 \rbrace$ (`80.9%` budget); `64` live Frozen-KV traces (`0.9825` prefill / `0.9891` tail / `0.9668` decode cosine). |
| **Live RTX PRO 6000 Modern `10K` + Matched-Template `Wagner` (`n=96`, `l2=10`, `t=0.4324`)** | $\mathbf{7}$ | $\mathbf{50.96}\ [45.84, 55.94]$ | — | $39.52\ [66.43\%]$ | $\mathbf{47.23}\ [66.21\%]$ | Matched-template (`prompt_style="legacy"`) Layer-29 `Wagner` probe (`1.00` train AUROC, `0.0%` train FAR, `zeno_flux = 0.1521`) sets a new dense QASPER record (`50.96`) and lifts `darksnail@5` by **`+7.72` F1** `[+3.28, +12.25]` over `v4_triad@5` ($p = 0.0002$, `54W / 27L / 119T`; `92.68%` dense retention; [`results/darksnail_v030_rtx6000_qasper_modern10k_summary.json`](../results/darksnail_v030_rtx6000_qasper_modern10k_summary.json)). |

![Live RTX PRO 6000 Track A NIAH, QASPER & Frozen-KV Fidelity](../results/track_a_rtx6000_dec2026_curves.png)

---

## 4. Embodied Interactive Evaluation on ARC-AGI-3 (`darksnail/arc3.py`): Relational Contact-Graph Sheaf $\mathcal G_{\mathrm{contact}}(F_t)$, Tropical Latch Sheaf & $\mathrm{SE}(2) \times \mathrm{FSA}$ Solvers

### 4.1 Relational Contact-Graph Predicate Induction (`ContactGraphSheaf`), Tropical Min-Plus Kleene Closure (`TropicalStateLatchSheaf`) & $\mathrm{SE}(2) \times \mathrm{FSA}$ Solvers

[`ContactGraphSheaf`](../darksnail/arc3.py) upgrades `RelationalOperatorDreamer` (`OnlineForwardOperatorDreamer`) from single-body ego translation to multi-body rigid-body contact mechanics over a cellular sheaf $\mathcal F$ on the dynamic 4-connected component contact graph $\mathcal G_{\mathrm{contact}}(F_t) = (\mathcal V_t, \mathcal E_t)$:
- **Stalks** $\mathcal F(u) = \mathfrak{se}(2) \cong \mathbb R^3$:
  - Each foreground component (`ContactNode`, $u \in \mathcal V_t$) carries an infinitesimal rigid-body velocity twist:
    - Twist vector: $\mathbf v_u = (v_{y,u}, v_{x,u}, \omega_u)^\top \in \mathfrak{se}(2)$.
    - Reference centroid: $\mathbf x_u = (y_u, x_u)^\top$.
- **Unilateral Contact Restriction Maps & Non-Penetration Coboundary (`ContactEdge.compute_coboundary`)**:
  - Across every touching pixel interface $e = (u, v) \in \mathcal E_t$:
    - Outward unit normal: $\mathbf n = (n_y, n_x)^\top$.
    - At contact midpoint $\mathbf p_{uv}$, the sheaf coboundary evaluates the normal relative velocity:

```math
(\delta \mathbf v)(e) = \bigl\langle \mathbf n_{uv}, \, \rho_{v \to e}(\mathbf v_v) - \rho_{u \to e}(\mathbf v_u) \bigr\rangle \ge 0
```

- **Five Induced Embodied Contact Predicates**:
  1. **Multi-Body Kinematic Push Chains**: Propagates $\mathrm{SE}(2)$ translations across arbitrary-length chains ($\text{Ego} \to \text{Tool} \to \text{Obstacle} \to \text{Free Space}$) via BFS in $H^0(\mathcal G_{\mathrm{contact}}; \mathcal F)$.
  2. **Wall & Obstacle Locking (`wall_lock` / `wall_collision`)**: Collapses the entire coupled chain in $H^0(\mathcal G_{\mathrm{contact}}; \mathcal F)$ to zero displacement whenever any downstream component in the contact cone impinges on an immovable wall or canvas boundary.
  3. **Container Nesting (`is_enclosed=True`)**: Detects objects nested inside hollow container cavities (`container_id`, `content_id`) and locks internal contents to co-translate rigidly with the container ($\mathbf v_{\mathrm{inner}} = \mathbf v_{\mathrm{container}}$).
  4. **Peg-in-Hole Cavity Docking (`detect_peg_docking`)**: Detects exact complementary shape insertion when a translated block fills an open receptor cavity (`cavity_fill_ratio >= 0.50`, `wall_contacts >= max(3, perim // 2)`).
  5. **Multi-Object Surface Clearing (Plow / Broom Sweeps)**: Simultaneously displaces multiple disjoint blocks contacting a wide pusher surface in a single action step.
- **Tropical Min-Plus Latch Sheaf (`TropicalStateLatchSheaf`) & Six First-Principles** $\mathrm{SE}(2) \times \mathrm{FSA}$ **Solvers (`solve_se2_fsa_plan`)**:
  - Computes the Tropical Min-Plus Kleene Closure $\mathbf C^\ast = \bigoplus_{m=0}^{N-1} \mathbf C^{\otimes m}$ over the tropical semiring $(\mathbb R \cup \lbrace +\infty \rbrace, \min, +)$ (`7,420` tropical rules, `60` FSA latch states across the 25-game benchmark, with order-2 tropical conjunctions and cross-level dihedral `D4` latch-homomorphism seeding).
  - Dispatches over six universal algebraic/geometric group solvers:
    1. **Coupled Ego-Payload Pick-and-Place** (`wa30` `5/9`).
    2. **Multi-Sprite Kick Cavity Homomorphism** (`ka59` `2/7`).
    3. **Dihedral Glyph Monoid Homomorphism** ($D_4$, `tr87` `6/6 WIN`).
    4. **Dihedral Locus Minkowski-Difference Cover** ($D_4$, `re86` `5/8`).
    5. **Pin-Matching Polyomino Assembly** ($\mathrm{SE}(2)$, `cn04` `6/6 WIN`).
    6. **Non-Abelian Skewer-Rail Permutation BFS with Gauge-Fiber Support Quotienting** (`sk48` `8/8 WIN`).

### 4.2 Offline CPU & Live `google/gemma-4-31B-it` Progression (`69 / 183` Levels, `25 / 25` Games, `5 / 25` Full Games Won, `22.744%` RHAE)

Verified offline CPU and live `google/gemma-4-31B-it` GPU benchmark results in [`results/darksnail_v030_rtx6000_arc3_cpu_summary.json`](../results/darksnail_v030_rtx6000_arc3_cpu_summary.json), [`results/darksnail_v030_rtx6000_arc3_multimodal_gemma4_summary.json`](../results/darksnail_v030_rtx6000_arc3_multimodal_gemma4_summary.json), [`results/darksnail_v030_rtx6000_arc3_per_game.csv`](../results/darksnail_v030_rtx6000_arc3_per_game.csv), [`results/darksnail_v030_arc3_cpu_summary.json`](../results/darksnail_v030_arc3_cpu_summary.json), [`results/darksnail_v030_arc3_multimodal_gemma4_summary.json`](../results/darksnail_v030_arc3_multimodal_gemma4_summary.json), [`results/darksnail_arc3_evaluation_summary.json`](../results/darksnail_arc3_evaluation_summary.json), and [`results/darksnail_m5_offline_no_gemma4_25games.json`](../results/darksnail_m5_offline_no_gemma4_25games.json):

| Agent Condition (`25` Games, `183` Levels, `max_actions = 1000`, `seed = 0`) | Levels Solved (`/ 183`) | Level Solve Rate (%) | Games with $\ge 1$ Level Solved (`/ 25`) | Full Games Won (`/ 25`) | Official RHAE Score (%) | Paired vs. Random Legal (`2 / 183`) | Paired vs. `v0.2.0` (`63 / 183`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unshielded_greedy` (No $\mathcal H_{\mathrm{clock}} \oplus \mathcal H_{\mathrm{nope}}$) | `1 / 183` | `0.55%` | `1 / 25` (`4.0%`) | `0 / 25` | `0.0002%` | — | — |
| `random_legal` (`ARC3RandomBaselineAgent`) | `2 / 183` | `1.09%` | `2 / 25` (`8.0%`) | `0 / 25` | `0.0013%` | Baseline | — |
| Milestone 5 + `ContactGraphSheaf` + Live `gemma-4-31B-it` (`203` Calls) | `30 / 183` | `16.39%` | `18 / 25` (`72.0%`) | `1 / 25` (`sb26`) | `4.8124%` | `+28 / -0` levels ($p = 2.56 \times 10^{-4}$) | — |
| `v0.2.0` Offline CPU (`TropicalStateLatchSheaf` + $\mathrm{SE}(2) \times \mathrm{FSA}$) ([`darksnail_m5_offline_no_gemma4_25games.json`](../results/darksnail_m5_offline_no_gemma4_25games.json)) | `63 / 183` | `34.43%` | `25 / 25` (`100.0%`) | `4 / 25` (`sb26, cn04, tr87, sk48`) | `19.9236%` | `+61 / -0` levels (`23W / 0L`, Wilcoxon $p = 1.94 \times 10^{-5}$) | Baseline |
| `v0.2.0` Live Colab `google/gemma-4-31B-it` Callosal (`192` Calls, `233.08s`) ([`darksnail_arc3_evaluation_summary.json`](../results/darksnail_arc3_evaluation_summary.json)) | `63 / 183` | `34.43%` | `25 / 25` (`100.0%`) | `4 / 25` (`sb26, cn04, tr87, sk48`) | `19.9237%` | `+61 / -0` levels (`23W / 0L`, Wilcoxon $p = 1.94 \times 10^{-5}$) | `+0.0001 pp` RHAE |
| `v0.3.0` A100 Colab Symbolic Core (`symbolic_offline`, `545.7s`) ([`darksnail_v030_arc3_cpu_summary.json`](../results/darksnail_v030_arc3_cpu_summary.json)) | `67 / 183` | `36.61%` | `25 / 25` (`100.0%`) | `5 / 25` (`sb26, cn04, tr87, sk48, re86`) | `22.5867%` | `+65 / -0` levels (`23W / 0L`) | `+4 / -0` levels, `+1` win, `+2.6631 pp` RHAE |
| `v0.3.0` Live Multimodal `google/gemma-4-31B-it` (`f0b293d`, `230` Calls, `3471.1s`) ([`darksnail_v030_arc3_multimodal_gemma4_summary.json`](../results/darksnail_v030_arc3_multimodal_gemma4_summary.json)) | `65 / 183` | `35.52%` | `24 / 25` (`96.0%`) | `5 / 25` (`sb26, cn04, tr87, sk48, re86`) | `22.5812%` | `+63 / -0` levels | `+2` levels, `+1` win, `+2.6575 pp` RHAE (`-2` vs. CPU) |
| **`v0.3.0` RTX PRO 6000 Upgraded CPU Symbolic** ([`darksnail_v030_rtx6000_arc3_cpu_summary.json`](../results/darksnail_v030_rtx6000_arc3_cpu_summary.json)) | **`69 / 183`** | **`37.70%`** | **`25 / 25` (`100.0%`)** | **`5 / 25` (`sb26, cn04, tr87, sk48, re86`)** | **`22.7440%`** | **`+67 / -0` levels** | **`+6 / -0` levels (`ka59 5/7`), `+1` win, `+2.8204 pp` (`+14.16%` rel) RHAE** |
| **`v0.3.0` RTX PRO 6000 Live Multimodal `gemma-4-31B-it` (`225` VLM Calls, Retrodiction-Gated)** ([`darksnail_v030_rtx6000_arc3_multimodal_gemma4_summary.json`](../results/darksnail_v030_rtx6000_arc3_multimodal_gemma4_summary.json)) | **`69 / 183`** | **`37.70%`** | **`25 / 25` (`100.0%`)** | **`5 / 25` (`sb26, cn04, tr87, sk48, re86`)** | **`22.7440%`** | **`+67 / -0` levels** | **`+6 / -0` vs. `v0.2.0`; `0` regressions (`25/25` ties vs. CPU, `400` resets)** |

![Project DarkSnail ARC-AGI-3 Per-Game Diagnostics and Milestone Progression](../results/darksnail_arc3_diagnostics.png)

- **`v0.3.0` Symbolic Core Breakthroughs (`67 / 183` Levels, `5 / 25` Full Game Wins, `0` Regressions)**: Exact $\mathrm{GF}(q)$ row-echelon solvers, unstranded `TropicalStateLatchSheaf` (`6,983` rules, `91` FSA latch states) + Petri-net P/T-invariants, topological $\beta_1$ cavity obstruction + Hungarian routing, Tarjan trapped-SCC restart, and elastic-anvil Minkowski configuration-space BFS (`_plan_elastic_rect_config_bfs` with border-clipped palette hitboxes) unlock a **5th complete game victory on `re86-8af5384d` (`8/8` levels in `611` actions, `0` resets, `10.5s` Colab / `11.5s` local CPU)** alongside **`ka59-38d34dbb` (`2/7 -> 3/7` in `140` actions)**, `sb26` (`8/8` in `124`), `cn04` (`6/6` in `186`), `tr87` (`6/6` in `216`), and `sk48` (`8/8` in `498`), with **zero trajectory differences (`0` diffs)** between Linux Colab CPU and Windows local CPU.
- **Scientific Ablation of Live Multimodal `google/gemma-4-31B-it` System-2 (`f0b293d`, `3471.1s`)**: After fixing pre-`f0b293d` `ObservedTransition` constructor and `Gemma4Processor.apply_chat_template` image-token issues so genuine `256x256` `SARBLOH` Blueprint + Blank-Image Vision-Ablation + `96`-token DSL VLM calls executed (`~13s/call` across `230` calls), live VLM deliberation sharply reduced hazard/trap resets (`ls20` `21 -> 12` [`-9`], `bp35` `78 -> 70` [`-8`], `tu93` `43 -> 35` [`-8`], `ar25` `5 -> 4`, `sp80` `53 -> 52`) and accelerated level completions (`lf52` L1 `86 -> 74`, `s5i5` L1 `704 -> 683`, `tu93` L2 `187 -> 185`). Simultaneously, injecting soft 1-step VLM action priors into tight-budget deterministic BFS perturbed `g50t` (`1 -> 0`) and `sc25` (`2 -> 1`, `-2` levels net vs. `67/183` symbolic core), establishing that multimodal System-2 should operate strictly as a **zero-regression, 100%-retrodiction-verified symbolic rule/subgoal compiler** rather than a soft 1-step BFS prior.

---

## 5. Broadcom BCM2712 Cortex-A76 Cache Simulation & Static Allocator Verification (`scripts/verify_bcm2712_cache.py`)

Full 50,000,000-reference set-associative LRU cache simulation against Broadcom BCM2712 Cortex-A76 cache geometry (simulated against BCM2712 cache geometry, not measured on physical Raspberry Pi 5 hardware) and static PE/ELF symbol-table audit receipts across all 5 `#![no_std]` `align(64)` Rust spoke arenas (`250,000,000` total simulated memory references, `50,000,000` per arena; see [`DARKSNAIL_ATLAS.md`](../DARKSNAIL_ATLAS.md) for the universal `triad-core` `894,912 B` `TriadUniversalArena` `0.0280%` / `0.02797%` simulated LLd miss receipt) are archived in [`results/bcm2712_cache_receipts.json`](../results/bcm2712_cache_receipts.json):

| Spoke Repository | `#![no_std]` Arena Struct | Size (`align(64)`) | Simulated L1d Hit Rate (`64 KB`, 4-Way) | Simulated L2 Hit Rate (`512 KB`, 8-Way) | Simulated L3 Hit Rate (`4.0 MB`, 16-Way) | **Simulated LLd Miss Rate (%) [Target `< 0.100%`]** | Dynamic Heap Allocations (`malloc`/`free`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`stylo`** | `TrackerStateArena` | `673,792 B` (`658.0 KB`) | `85.75%` | `87.52%` | `98.82%` | **`0.02106%` (PASS)** | `0` (`ZERO_DYNAMIC_ALLOCATIONS_VERIFIED`) |
| **`toposnail`** | `TopoStateArena` | `1,472,448 B` (`1,437.9 KB`) | `68.02%` | `32.60%` | `99.79%` | **`0.04601%` (PASS)** | `0` (`ZERO_DYNAMIC_ALLOCATIONS_VERIFIED`) |
| **`robosnail`** | `RoboSnailArena` | `731,456 B` (`714.3 KB`) | `93.92%` | `73.75%` | `98.57%` | **`0.02286%` (PASS)** | `0` (`ZERO_DYNAMIC_ALLOCATIONS_VERIFIED`) |
| **`lob-triad`** | `LOBStateArena` | `254,720 B` (`248.8 KB`) | `91.75%` | `99.90%` | `0.00%` (Fits in L2) | **`0.00796%` (PASS)** | `0` (`ZERO_DYNAMIC_ALLOCATIONS_VERIFIED`) |
| **`quakesnail`** | `QuakeSnailArena` | `1,745,552 B` (`1,704.6 KB`) | `67.18%` | `70.12%` | `99.44%` | **`0.05455%` (PASS)** | `0` (`ZERO_DYNAMIC_ALLOCATIONS_VERIFIED`) |
| **Aggregate (`5` Arenas)** | **`250,000,000` Refs** | — | — | — | — | **Mean: `0.03049%` / Max: `0.05455%` (PASS)** | **`0` Across All 5 Compiled Binaries** |

---

## 6. Live RTX PRO 6000 (`sm_120`, `94.97 GiB`) Ultra-Long-Context Systems: Tiered Cold-KV (`64K–256K`), Bit-Plane `Q8_0` LM Head & `32K` Fable Two-Hop

Executed end-to-end on GCP Cloud Run GPU (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `94.97 GiB` GDDR7, `torch 2.11.0+cu128`, `transformers 5.27.1`, native `bfloat16` `google/gemma-4-31B-it` mounted read-only via GCS FUSE) via [`notebooks/darksnail_longctx_hyperopt_colab.ipynb`](../notebooks/darksnail_longctx_hyperopt_colab.ipynb) and [`scripts/gcp_gpu_runner/`](../scripts/gcp_gpu_runner/).

### 6.1 Tiered Cold-KV Cache + `EXPAND=12` + 3-Point Morse-MAD Coalescing (`darksnail/cold_kv.py`, `darksnail/window_expand.py`)

Archived in [`results/cold_kv_64k_256k_receipt.json`](../results/cold_kv_64k_256k_receipt.json):
- **`16K` Bit-Exact Multi-Tier Parity (`10` Global `bfloat16` Layers):** `ram_gather_max_err = 0.0`, `mmap_gather_max_err = 0.0`, `mmap_ssd_bytes_written = 0`, `mmap_sha256_unchanged = true`.
- **Cold-KV Sweep (`64K–256K`, `k = 256` Active Blocks):**

| Context Length | Vanilla `Top-K` p50 (`ms`) | `EXPAND=12` + Morse p50 (`ms`) | Decode Speedup | Cache Hit Rate (`Vanilla -> EXPAND+Morse`) | PCIe H2D Traffic (`Vanilla -> EXPAND+Morse`) | Evictions (`Vanilla -> EXPAND+Morse`) | Contiguous Burst / DMA Reduction |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64K` | `0.413` | **`0.321`** | **`1.29x`** | `81.35% -> 93.29%` | `286.5 MB -> 103.0 MB` (**`2.78x`** less) | `573 -> 206` | `8.03x` burst / `3.49x` DMA |
| `128K` | `0.440` | **`0.361`** | **`1.22x`** | `79.26% -> 87.70%` | `318.5 MB -> 189.0 MB` (**`1.69x`** less) | `637 -> 378` | `8.00x` burst / `4.85x` DMA |
| `256K` | `0.487` | **`0.279`** | **`1.75x`** | `72.92% -> 93.98%` | `416.0 MB -> 92.5 MB` (**`4.50x`** less) | `832 -> 185` | `8.00x` burst / `4.41x` DMA (`0 B` SSD writes) |

![Tiered Cold-KV Decode Latency and DMA Coalescing on RTX PRO 6000](../results/cold_kv_latency_and_coalescing.png)

### 6.2 Exact 2-Stage Bit-Plane `Q8_0` LM Head on Live Gemma 4 31B (`darksnail/bitplane_lmhead.py`)

Archived in [`results/bitplane_lmhead_receipt.json`](../results/bitplane_lmhead_receipt.json):
- **Live Geometry:** `[262144, 5376]` tied output embeddings from `google/gemma-4-31B-it` (`softcap = 30.0`, `wrap = 0.42s`, `used_triton = true`).
- **Exactness Guarantees:** **`100 / 100` (`100.0%`) bit-exact greedy argmax parity** and **`100 / 100` softcap monotonicity**, empirically matching `bitplane_upper_bound_sound` and `softcap_strict_mono_on_real` in `ColdKVBitPlane.lean`.
- **Empirical Pruning & Latency Finding:** On real Gemma 4 tied embeddings, Stage-1 Cauchy-Schwarz bounds pruned a mean of `28.16%` of the vocabulary (`188,331` mean Stage-2 survivors; bimodal across `100` hidden states with `10` states pruning `> 95%` and ~50 states pruning `< 15%`), resulting in `49.076 ms` p50 vs. `1.915 ms` p50 dense `bfloat16` cuBLAS on RTX PRO 6000 (`1.8 TB/s` GDDR7). This establishes exactness on live weights while pinpointing mean-centered / PCA residual upper bounds and bandwidth-starved edge GPUs as the key levers for net wall-clock speedup.

![Bit-Plane Q8_0 LM Head Stage-1 Pruning and Latency on Gemma 4 31B](../results/bitplane_lmhead_pruning_and_latency.png)

### 6.3 Fable `32K` High-Entropy Two-Hop Evaluation (`darksnail/fable_eval.py`)

Archived in [`results/fable_twohop_eval_receipt.json`](../results/fable_twohop_eval_receipt.json):
- **Benchmark Construction:** `32,780`-token deterministic code archive (`seed = 1729`, `244` unique blocks, `6.36 bits` Shannon entropy) embedding `Fact A` (`ROOK-2214-DELTA`, `Dr. Imura`) at `5.0%` depth, `Decoy 1` (`ROOK-2214-GAMMA`, `Dr. Sato`) at `33.1%`, `Decoy 2` (`HERON-0455-LIMA`, `Dr. Vance`) at `66.0%`, and `Fact B` (`HERON-0455-KILO`, `Dr. Imura`) at `94.1%`.
- **Offline `4,096`-Block Routing Ablation (`k = 256`, `12` Trials):**

| Routing Policy | `Fact A` Hit (`5.0%` Depth) | `Fact B` Hit (`94.1%` Depth) | Full Two-Hop Hit | Decoy Capture | Routing p50 (`ms`) | Predicted Rung |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla` | `0.00` | `1.00` | `0.00` | `0.00` | `0.021` | `FAIL_RECENCY` |
| `expand` | `0.00` | `1.00` | `0.00` | `0.00` | `0.567` | `FAIL_RECENCY` |
| **`morse_mad`** | **`1.00`** | **`1.00`** | **`1.00`** | **`0.00`** | **`0.186`** | **`CLEAN_PASS`** |

- **Live `google/gemma-4-31B-it` `34,816`-Token Generation (RTX PRO 6000 `bfloat16`, Chunked SDPA Prefill):** Achieved **`CLEAN_PASS` (rung 5/5)** — verbatim output `"1. Original code: ROOK-2214-DELTA; Authorized by: Dr. Imura.\n2. Active replacement: HERON-0455-KILO."` with zero decoy hits, zero author bleed, and zero confabulated suffixes/values across `46` decode steps (`118.26 ms` p50, `8.45 tok/s` steady).

![Fable 32K High-Entropy Two-Hop Retrieval and Routing Latency](../results/fable_twohop_eval.png)

---

## 7. Weight-Space Programming, Reversible `p-RoPE` Surgery & Automated `Stiefel-LoRA` (Pillar 4 Overnight Suite)

Full specification and provenance in [`docs/WEIGHT_SPACE_SURGERY_AND_STIEFEL_LORA.md`](WEIGHT_SPACE_SURGERY_AND_STIEFEL_LORA.md) and [`results/ws_surgery_pillar4_overnight_20261221/`](../results/ws_surgery_pillar4_overnight_20261221/) (executed on native `bfloat16` `google/gemma-4-31B-it` via [`notebooks/darksnail_weight_space_surgery_overnight_colab.ipynb`](../notebooks/darksnail_weight_space_surgery_overnight_colab.ipynb)):

- **Track 1 (`5-bit 4+1` Bit-Plane `Q8_0` LM Head, [`weight_space_lmhead_receipt.json`](../results/ws_surgery_pillar4_overnight_20261221/weight_space_lmhead_receipt.json)):** Upgraded the initial `49.076 ms` `4-bit` LM head to fused `5-bit (4+1)` Triton kernels with zero-loop GPU `argmax_exact`, reaching **`1.286 ms` p50 at `B = 1` (`1.484x` faster than dense `bfloat16` cuBLAS `1.909 ms`, `777.5 tok/s`, `99.967%` prune / `87` survivors, `0 B` transform, `100%` `Q8` / `99%` `FP32` parity)** and **`1.528 ms` (`1.249x`, `42` survivors, `100/100` `Q8` & `FP32` parity)** with the `8.21 MiB` Block-Hadamard + `PCA-8` transform.
- **Track 3 / Loop B (Verifier-Gated `Stiefel-LoRA` + Shared-Prefix-Masked APEX, [`loopb_overnight_receipt.json`](../results/ws_surgery_pillar4_overnight_20261221/loopb_overnight_receipt.json)):** On `100` balanced held-out 5-family `64x64` grid-POMDP episodes (`20` per family, `0 / 80` rollbacks), **both checkpoints are pinned** in `checkpoints/weight_space_surgery/`:
  - **Stage B1 (64-step offline APEX peak, `gemma4_arc3_dsl_stageB1_offline_stiefel_lora.safetensors`, `18.60 MiB`, `sha256:15fb647b`):** Lifts clean pass rate **`49.0% -> 91.0%` (`+42.0 pp`, non-overlapping Wilson 95% CIs `[39.42%, 58.65%]` vs. `[83.77%, 95.19%]`, `94.71%` verified rule rate)** — hitting `100%` on `fluent_delta` & `spatial_focus_hud` (`+90 pp`), `95%` on `cavity_subgoal` & `fluent_conservation` (`+65 pp`), and `65%` on `latch_guard` (`+35 pp`).
  - **Stage B2 (80-step final + on-policy RLVR, `gemma4_arc3_dsl_overnight_stiefel_lora.safetensors`, `18.60 MiB`, `sha256:83d83474`):** Holds at **`90.0%` (`+41.0 pp`, `[82.56%, 94.48%]`, `94.18%` verified rule rate, `latch_guard 60.0%`)**.
- **Track 2 & Track 3 / Loop A (`n = 200` LongBench QASPER 5-Arm Ablation, [`qasper_n200_ablation_receipt.json`](../results/ws_surgery_pillar4_overnight_20261221/qasper_n200_ablation_receipt.json) & [`qasper_n200_shielded_darksnail_ablation_receipt.json`](../results/ws_surgery_pillar4_overnight_20261221/qasper_n200_shielded_darksnail_ablation_receipt.json)):** Dense `r = 0` ceiling replicated at `49.997%` (`[44.89%, 55.23%]`). Enabling DarkSnail Beltrami shielding + physical `block_sparse` routing lifted `r = 5` from `39.905% -> 46.281%` (`+6.38 pp`). Restricting Loop A to `L35..L59` (`13.28 MiB`) eliminated all lower/mid-layer gradient spikes (`max <= 1.91` vs. `512.13` at `L29` and `203.31` at `L23`, `arXiv:2611.27243v1`) and cut answer-span KL `-21.9%` (`0.3614 -> 0.2821`), landing at exact statistical parity on shielded `r = 5` (`46.051%`, `-0.230%`, `7W / 11L / 182T`, `p = 0.566`), while Track 2's `24.66 KiB` reversible `q_nope`/MLP patch (`0.0` exact revert) scored `+0.447%` unshielded (`40.352%`, `p = 0.234`) and `-0.840%` shielded (`45.441%`, `p = 0.295`).

---

## 8. DarkSnail `v0.4.0` JEPA Cross-Pollination: Stage 4 Cloud Run RTX PRO 6000 4-Arm Ablation

Full architecture, provenance, and scientific discussion in [`docs/DARKSNAIL_V04_JEPA_CROSS_POLLINATION.md`](DARKSNAIL_V04_JEPA_CROSS_POLLINATION.md); verified receipts in [`results/v04_jepa_rtx6000_20261228/`](../results/v04_jepa_rtx6000_20261228/) and pinned delta checkpoints (`20.22 MiB` combined) in [`checkpoints/jepa_v04/SHA256SUMS.txt`](../checkpoints/jepa_v04/SHA256SUMS.txt) (executed on GCP Cloud Run Jobs **NVIDIA RTX PRO 6000 Blackwell `96 GiB`** via [`notebooks/darksnail_v04_jepa_colab.ipynb`](../notebooks/darksnail_v04_jepa_colab.ipynb), `elapsed_sec = 3,753.13s`, `gcs_sdk_parallel` `58.25 GiB` direct-to-VRAM stream at `53.53 MB/s`, `tmpfs_delta_bytes = 2,520 B` [`~0 B` tmpfs writes], `total_output_mb = 20.694 MiB <= 512 MiB`).

- **Phase 3b Wide `SphericalForkJEPASidecar` ([`phase3b_fork_jepa_receipt.json`](../results/v04_jepa_rtx6000_20261228/phase3b_fork_jepa_receipt.json)):** `5,100,434` params (`19.84 MiB`), `8,192` train / `256` val zero-leakage synthetic cloned-state forks ($H = 4$, `16` epochs with `CosineAnnealingLR` + best-epoch restoration, `103.35s` on RTX PRO 6000): monotonic total loss `0.561089 -> 0.467255` (`fork_loss 0.2994 -> 0.2514`, `drift_loss 0.0923 -> 0.0590`), held-out **`val_mean_fork_diff_l2 = 0.099537`**, **`val_k16_max_radial_drift = 1.192e-7`**.
- **Phase 3a Layer-29 + `VLJEPACallosalGate` ([`phase3a_vljepa_gate_receipt.json`](../results/v04_jepa_rtx6000_20261228/phase3a_vljepa_gate_receipt.json)):** `99,073` params (`388.0 KiB`), `1,024` train (`4,003` transitions) / `128` val (`501` transitions) with `live_z_pred_used = True` (`15` epochs, `163.86s`): loss `0.632163 -> 0.434456`, held-out **`AUROC = 1.0000`**, **`precision = 1.0000`**, **`false_alarm_rate = 0.0000`**, **`MAE = 0.01096`**, **`wake_rate = 31.08%`**, **`calibrated_tau_wake = 0.58905`** ($\alpha = 0.05$ split-conformal), **`calibrated_drift_risk_threshold = 0.89711`** (val p95), standalone & combined `.safetensors` reload parity verified.

### 8.1 Full 25-Game (`183`-Level) 4-Arm Paired ARC-AGI-3 Ablation (`ARC3_SEED = 0`, `max_actions = 1000`)

| Arm ([`four_arm_arc3_ablation_receipt.json`](../results/v04_jepa_rtx6000_20261228/four_arm_arc3_ablation_receipt.json)) | Levels Solved (`/ 183`) | Full Wins (`/ 25`) | Official RHAE (%) | VLM Calls | Verified / Total DSL (Retro %) | Live JEPA Forks / Updates (Max Radial Drift) | Wall Time (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm_a_cpu_v030` (CPU Symbolic `v0.3.0`) | `69 / 183` (`37.70%`) | `5 / 25` (PASS) | `22.7440%` | `0` | `0 / 0` (`0.00%`) | — | `232.16` |
| `arm_b_phase0_stiefel_lora` (Gemma-4 + Stage B1 + 1-Prefill) | `69 / 183` (`37.70%`) | `5 / 25` (PASS) | `22.7440%` | `225` | `31 / 158` (`19.62%`) | — | `960.28` |
| `arm_c_cpu_online_fork_jepa` (CPU + `18.8K` Online Fork-JEPA) | `69 / 183` (`37.70%`) | `5 / 25` (PASS) | `22.7440%` | `0` | `0 / 0` (`0.00%`) | `19,495` / `859` (`1.192e-7`) | `288.36` |
| **`arm_d_full_v04` (Full `v0.4.0`: Wide Fork-JEPA + `VL-JEPA` Gate)** | **`69 / 183` (`37.70%`)** | **`5 / 25` (PASS)** | **`22.7440%`** | **`144` (`-36.0%`)** | **`13 / 103` (`12.62%`)** | **`19,484` / `576` (`1.192e-7`)** | **`814.78` (`-15.2%` vs. B / `-21.2%` vs. `v0.3.0`)** |

All pairwise arm comparisons show **`0` discordant levels out of `183`** (`exact_mcnemar_p = 1.000`, `25 / 25` game ties), with **`0` VLM calls** on all 5 winning games (`cn04`, `re86`, `sb26`, `sk48`, `tr87`) plus complete VLM suppression on `sc25` (`18 -> 0`), `lp85` (`7 -> 0`), and `tn36` (`7 -> 0`).

![DarkSnail v0.4 JEPA 4-Arm Ablation Diagnostics](../results/v04_jepa_rtx6000_20261228/v04_jepa_ablation_diagnostics.png)

---

## 9. DarkSnail `v0.5.0` Stall-Activated Goal Solver & Executable `@goal_*` VLM DSL: Stage 2 RTX PRO 6000 4-Arm Ablation (`71 / 183`)

Full architecture, Option 3 / Option 4 breakdown, and SHA-256 provenance in [`docs/DARKSNAIL_V05_STALL_GOAL_SOLVER.md`](DARKSNAIL_V05_STALL_GOAL_SOLVER.md); verified Stage 2 receipts in [`results/v05_goal_solver_rtx6000_20261228/`](../results/v05_goal_solver_rtx6000_20261228/) and pinned Goal-DSL `Stiefel-LoRA` (`18.60 MiB`) in [`checkpoints/goal_dsl_v05/SHA256SUMS.txt`](../checkpoints/goal_dsl_v05/SHA256SUMS.txt) (executed on GCP Cloud Run Jobs **NVIDIA RTX PRO 6000 Blackwell `96 GiB`** via [`notebooks/darksnail_v05_goal_solver_colab.ipynb`](../notebooks/darksnail_v05_goal_solver_colab.ipynb), `elapsed_sec = 4,108.72s` [`68.5 min`], `gcs_sdk_parallel` `62.55 GB` @ `53.92 MB/s`, `tmpfs_delta_bytes = 2,732 B`).

- **In-Notebook `v0.5.0` Goal-DSL `Stiefel-LoRA` ([`v05_goal_lora_train_receipt.json`](../results/v05_goal_solver_rtx6000_20261228/v05_goal_lora_train_receipt.json)):** `360` train / `60` val zero-leakage synthetic `@goal_*` episodes (`30` steps @ `batch_episodes = 12`, `0/30` rollbacks, `849.26s`, **`peak_vram_gib = 60.828 / 96 GiB`**, `use_cache_restored = true`, `max_stiefel_error <= 2.01e-5`) lifts held-out 6-family clean pass **`68.3%` (`41/60`, CI `[55.77%, 78.69%]`) -> `80.0%` (`48/60`, CI `[68.22%, 88.17%]`, `+11.7 pp`)** and verified rule rate **`74.4% -> 83.3%`** (`val_loss_after: 0.23441 -> 0.02981`; `goal_clear 100%`, `goal_contact 80% -> 100%`, `goal_sequence 60% -> 100%`, `goal_match_color_count 90%`, `goal_merge 10% -> 30%`, `goal_align_bbox 70% -> 60%`).

### 9.1 Full 25-Game (`183`-Level) 4-Arm Paired ARC-AGI-3 Ladder (`ARC3_SEED = 0`, `max_actions = 1000`)

| Arm ([`four_arm_v05_ablation_receipt.json`](../results/v05_goal_solver_rtx6000_20261228/four_arm_v05_ablation_receipt.json)) | Levels Solved (`/ 183`) | Full Wins (`/ 25`) | Official RHAE (%) | VLM Calls | Peak Verified `@goal_*` (End) | Live JEPA Forks (Max Radial Drift) | Wall Time (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm_a_v04_cpu_baseline` (`v0.4` CPU Baseline) | `69 / 183` (`37.70%`) | `5 / 25` (PASS) | `22.7440%` | `0` | `0` (`0`) | — | `237.17` |
| `arm_b_v05_option3_cpu` (`v0.5` Option 3 CPU) | `70 / 183` (`38.25%`, `+1`) | `5 / 25` (PASS) | `22.7485%` | `0` | `0` (`0`) | — | `388.10` |
| `arm_c_v05_zeroshot_vlm_goal_dsl` (`v0.5` Opt3+Opt4 Zero-Shot Gemma-4) | `71 / 183` (`38.80%`, `+2`) | `5 / 25` (PASS) | `22.7488%` | `161` | `15` / `12` games (`6`) | `19,375` (`1.192e-7`) | `728.90` |
| **`arm_d_v05_goal_lora_full` (`v0.5` Full + Goal-DSL `Stiefel-LoRA`)** | **`71 / 183` (`38.80%`, `+2`)** | **`5 / 25` (PASS)** | **`22.7494%`** | **`159` (`-29.3%`)** | **`12` / `12` games (`4`)** | **`19,368` (`1.192e-7`)** | **`740.93` (`-28.3%` vs. `v0.3.0`)** |

Zero regressions across all 25/25 games and all 4 arms (all 5 canonical wins bit-identical with `0` VLM calls): Option 3 cracks **`sc25` L3 (`2/6 -> 3/6`, L2 accelerated `517 -> 400`, L3@787)** on CPU, and Option 4 cracks **`ar25` L2 (`1/8 -> 2/8`, L2@933 Arm C / L2@953 Arm D with `25%` fewer VLM calls `9` vs. `12`)** — DarkSnail's first live Gemma-4-31B solve — while Arm D holds `tu93` L3 at `494` actions (`22.7494%` RHAE, `3` RHAE wins / `0` losses vs. Arm A).

![DarkSnail v0.5 Stall-Activated Goal Solver 4-Arm Diagnostics](../results/v05_goal_solver_rtx6000_20261228/v05_goal_solver_diagnostics.png)

---

## 10. Macro-Causal Planning & `S_16` Role Abstraction (`v0.6.1b`, `71 / 183`)

Full specification in [`docs/DARKSNAIL_V06_MACRO_CAUSAL.md`](DARKSNAIL_V06_MACRO_CAUSAL.md); receipts in [`results/v061b_macro_causal_rtx6000_20261229/`](../results/v061b_macro_causal_rtx6000_20261229/). Introducing `OptionLevelBeamPlanner`, `CausalSubgoalStack`, `S_16` color-role abstraction, Topological HUD briefings, and strict stall-gated VLM orthogonality achieved exact **`71 / 183` (`38.80%`, `5 / 25` wins, `22.7604%` RHAE)** with `0` regressions across all 4 arms (`tu93 = 4/9`, `sc25 = 3/6`, `ka59 = 5/7`), while the balanced 6-family `Stiefel-LoRA` reached **`93.33%`** held-out clean pass (`+41.67 pp`, `60/60` exact EOS stopping).

| Arm (`ARC3_SEED = 0`, `25` Games, `183` Levels) | Levels Solved | Wins | Official RHAE | VLM Calls | Verified / Rej. `@goal_*` | Reval. | Wall (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `arm_a_v05_option3_cpu` | `71 / 183` (`38.80%`) | `5 / 25` | `22.7604%` | `0` | `—` | `0` | `408.7` |
| `arm_b_v06_macro_causal_cpu` | `71 / 183` (`38.80%`) | `5 / 25` | `22.7603%` | `0` | `—` | `0` | `610.0` |
| `arm_c_v06_zeroshot_vlm` | `71 / 183` (`38.80%`) | `5 / 25` | `22.7604%` | `149` | `10 / 85` | `7` | `898.9` |
| `arm_d_v06_full_goal_lora` | `71 / 183` (`38.80%`) | `5 / 25` | `22.7604%` | `149` | `13 / 78` | `11` | `898.2` |

---

## 11. Empirical Mirage Falsification, Click Laws & 8-Schema Goal-DSL (`v0.7.0`, `72 / 183`)

Full specification in [`docs/DARKSNAIL_V07_FALSIFICATION_CLICK.md`](DARKSNAIL_V07_FALSIFICATION_CLICK.md); receipts in [`results/v07_falsification_click_rtx6000_20261229/`](../results/v07_falsification_click_rtx6000_20261229/). Adding latch-scoped mirage falsification, `ComponentClickDreamer` (100% exact pixel retrodiction), and 8-schema `@goal_*` synthesis (`+goal_match_pattern`, `+goal_uniform_color`) lifted both VLM arms to **`72 / 183` (`39.34%`, `0` regressions)** with complementary unlocks (`ar25` L2 in Zero-Shot, `lf52` L2 in LoRA -> `73 / 183` disjoint union). The 52-step balanced 8-family LoRA reached **`92.5%`** held-out clean pass (`74/80`, `79/80` parsed rules, `0` rollbacks).

| Arm (`ARC3_SEED = 0`, `25` Games, `183` Levels) | Levels Solved | Wins | Official RHAE | VLM Calls | Active / Cumul. `@goal_*` | Click Preds | Wall (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `arm_a_v061b_cpu_control` | `71 / 183` (`38.80%`) | `5 / 25` | `22.7603%` | `0` | `0 / 0` | `—` | `606.4` |
| `arm_b_v07_falsification_click_cpu` | `71 / 183` (`38.80%`) | `5 / 25` | `22.7589%` | `0` | `0 / 0` | `5,768` | `1,062.1` |
| `arm_c_v07_zeroshot_vlm` | `72 / 183` (`39.34%`) | `5 / 25` | `22.7599%` | `158` | `2 / 11` | `5,768` | `1,342.4` |
| `arm_d_v07_full_goal_lora` | `72 / 183` (`39.34%`) | `5 / 25` | `22.7602%` | `153` | `3 / 10` | `5,768` | `1,290.8` |

---

## 12. Current Benchmark: Modular `arc3`, Playfield Click Laws & Greedy-Anchored `pass@4` (`v0.8.1`, `72 / 183`)

Full specification and forensic history (including the intermediate `v0.8.0` wake-gate / `top_p` collapse analysis) reside in [`docs/DARKSNAIL_V08_BEST_OF_K_CLICK.md`](DARKSNAIL_V08_BEST_OF_K_CLICK.md); sanitized receipts reside in [`results/v081_best_of_k_click_rtx6000_20261230/`](../results/v081_best_of_k_click_rtx6000_20261230/).

- **Canonical 8-Family Goal-DSL `Stiefel-LoRA` (`checkpoints/goal_dsl_v08/`):** `56`-step training (`640` train / `80` uniform val, `0` rollbacks, `14/14` global modules `L23..L59`) lifted held-out clean pass **`10.0% -> 93.75%`** (`75/80`, Wilson 95% CI `[86.19%, 97.30%]`) and cut validation NLL `3.26x` to **`0.08945`** (`81/80` parsed rules).

| Arm (`ARC3_SEED = 0`, `25` Games, `183` Levels, `max_actions = 1000`) | Levels Solved | Wins | Official RHAE | VLM Calls | Cumul. / Active `@goal_*` | Rej. DSL | Click Preds | Wall (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `arm_a_v07_cpu_wide_jepa` | `71 / 183` (`38.80%`) | `5 / 25` | `22.7587%` | `0` | `0 / 0` | `0` | `5,768` | `1,090.4` |
| `arm_b_v08_click_laws_cpu` | `71 / 183` (`38.80%`) | `5 / 25` | `22.7587%` | `0` | `0 / 0` | `0` | `17,541` | `1,109.3` |
| `arm_c_v08_zeroshot_pass4` | `72 / 183` (`39.34%`) | `5 / 25` | `22.7598%` | `162` | `12 / 3` | `116` | `17,543` | `1,566.9` |
| **`arm_d_v08_full_canonical_lora_pass4`** | **`72 / 183` (`39.34%`)** | **`5 / 25`** | **`22.7601%`** | **`157`** | **`13 / 5`** | **`106`** | **`17,543`** | **`1,533.1`** |

Zero regressions across all 25 games (`5/5` canonical wins bit-exact: `cn04` `186`, `re86` `611`, `sb26` `124`, `sk48` `498`, `tr87` `216`), `tu93` restored to `4/9`, `ar25` L2 unlocked in Zero-Shot, `lf52` L2 unlocked in Canonical LoRA (disjoint union **`73 / 183`**, `39.89%`), and **`13` cumulative / `5` end-active** verified `@goal_*` rules (`81` unique backup candidates, `0` fallbacks / `0` errors across `137` batched multimodal backup calls).

![DarkSnail v0.8.1 Best-of-K and Click-Law Diagnostics](../results/v081_best_of_k_click_rtx6000_20261230/v08_best_of_k_click_diagnostics.png)

---

## 13. Checkpoint Index (Active vs. Archived)

All committed `.safetensors` files under `checkpoints/` are verified via `SHA256SUMS.txt` in their respective directories.

| Status | Path | Size | Role |
| :---: | :--- | :---: | :--- |
| **Active** | `checkpoints/router_sidecars/gemma4_31b_router_v5_dec2026.safetensors` | `29.11 MiB` | Current KV-grouped binary `D-LSA` Gemma 4 31B router (`100%` NIAH at `r=2..5`). |
| **Active** | `checkpoints/router_sidecars/llama31_8b_router_v3.safetensors` | `11.56 MiB` | Cross-backbone `Meta-Llama-3.1-8B-Instruct` router. |
| **Active** | `checkpoints/jepa_v04/spherical_fork_jepa_v04_wide.safetensors` | `19.84 MiB` | Unified `5.10M` wide `SphericalForkJEPASidecar` + calibrated `VLJEPACallosalGate`. |
| **Active** | `checkpoints/jepa_v04/vljepa_callosal_gate_v04.safetensors` | `388.0 KiB` | Standalone `99K` `VLJEPACallosalGate` (`AUROC = 1.0000`). |
| **Active** | `checkpoints/weight_space_surgery/gemma4_lmhead_transform_5bit.safetensors` | `8.21 MiB` | Block-Hadamard + `PCA-8` rotation sidecar for `5-bit (4+1)` LM head. |
| **Active** | `checkpoints/weight_space_surgery/gemma4_neuron_surgery_patch.safetensors` | `24.66 KiB` | Reversible `L29/L35/L41` `q_nope` + MLP surgery patch (`0.0` revert error). |
| **Active** | `checkpoints/goal_dsl_v08/gemma4_arc3_v08_goal_dsl_stiefel_lora.safetensors` | `18.60 MiB` | Current canonical 8-family `@goal_*` `Stiefel-LoRA` (`93.75%` val pass). |
| Archived | `checkpoints/router_sidecars/gemma4_31b_router_v4.safetensors` | `81.43 MiB` | Superseded `v0.2.0` Gemma 4 router (retained for baseline reproduction). |
| Archived | `checkpoints/weight_space_surgery/gemma4_arc3_dsl_stageB1_offline_stiefel_lora.safetensors` | `18.60 MiB` | 5-family POMDP DSL offline APEX peak (`91.0%` val pass). |
| Archived | `checkpoints/weight_space_surgery/gemma4_arc3_dsl_overnight_stiefel_lora.safetensors` | `18.60 MiB` | 5-family POMDP DSL + RLVR final (`90.0%` val pass). |
| Archived | `checkpoints/goal_dsl_v05/gemma4_arc3_v05_goal_dsl_stiefel_lora.safetensors` | `18.60 MiB` | `v0.5.0` 6-family `@goal_*` adapter (`80.0%` val pass). |
| Archived | `checkpoints/goal_dsl_v061/gemma4_arc3_v061_goal_dsl_stiefel_lora.safetensors` | `18.60 MiB` | `v0.6.1` balanced 6-family adapter (`93.33%` val pass). |
| Archived | `checkpoints/goal_dsl_v07/gemma4_arc3_v07_goal_dsl_stiefel_lora.safetensors` | `18.60 MiB` | `v0.7.0` non-canonical 8-family adapter (`92.5%` val pass). |
