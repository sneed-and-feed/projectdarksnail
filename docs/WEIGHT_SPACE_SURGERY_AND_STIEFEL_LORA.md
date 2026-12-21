# Weight-Space Programming, Reversible `p-RoPE` Surgery & Automated `Stiefel-LoRA` on `google/gemma-4-31B-it`

This document specifies the three frozen-backbone intervention tracks added to Project DarkSnail on `feat/weight-space-surgery-stiefel-lora` and archives the live **NVIDIA RTX PRO 6000 Blackwell (`96 GiB`)** verification receipts from the Pillar 4 overnight suite ([`results/ws_surgery_pillar4_overnight_20261221/`](../results/ws_surgery_pillar4_overnight_20261221/)).

All three tracks operate strictly on frozen **`google/gemma-4-31B-it`** (`bfloat16`, $L = 60$ `5:1` Local/Global layers, $d = 5376$, `global_head_dim = 512`, `H_kv_global = 4`, `attention_k_eq_v = True`, 25% `p-RoPE` on Global layers `[5, 11, 17, 23, 29, 35, 41, 47, 53, 59]`, tied `[262144, 5376]` embeddings, `softcap = 30.0`) using **delta-only `.safetensors` artifacts** (`< 512 MB` total; zero merged 58 GiB checkpoints written to disk).

---

## 1. Track 1 — Weight-Space Programming (`5-Bit 4+1` Bit-Plane `Q8_0` LM Head)

**Modules:** [`darksnail/bitplane_lmhead.py`](../darksnail/bitplane_lmhead.py), [`darksnail/weight_space.py`](../darksnail/weight_space.py)  
**Formal Proofs:** [`formalization/WeightSpaceSurgery.lean`](../formalization/WeightSpaceSurgery.lean) (`35` theorems, `0 sorry`)  
**Receipt:** [`results/ws_surgery_pillar4_overnight_20261221/weight_space_lmhead_receipt.json`](../results/ws_surgery_pillar4_overnight_20261221/weight_space_lmhead_receipt.json)

### Mechanism
On `google/gemma-4-31B-it`, the tied `[262144, 5376]` output projection is bandwidth-bound at decode batch size $B = 1$ (`1.909 ms` p50 under dense `bfloat16` cuBLAS on Blackwell GDDR7). Splitting signed 8-bit `Q8_0` weights into an upper bit-plane (`hi_bits`) and residual lower bit-plane (`lo_bits`) enables exact 2-stage Cauchy-Schwarz pruning that preserves greedy `argmax` under Gemma 4's strictly monotonic `softcap * tanh(z / softcap)` nonlinearity:

- **Why `4+4` stalled (`2.135 ms`, `0.894x`):** With `hi_bits = 4`, the lower-plane residual norm ratio $\rho_{\mathrm{lo}} = 0.0216$ left `194,349` mean survivors (`25.86%` prune across `100` hidden states).
- **Why `5-bit (4+1)` breaks through (`1.286 ms`, `1.484x` vs. cuBLAS `bf16`):** Moving 1 extra MSB into a compact 1-bit sign/extension plane (`hi_bits = 5`, `lo_bits = 3`) halves $\rho_{\mathrm{lo}}$ by `2.01x` (`0.0216 -> 0.0108`), jumping vocabulary pruning to **`99.97%–99.98%` at `B = 1` (`42–87` survivors out of `262,144`)** and **`98.06%–98.29%` across `100` live hidden states**.
- **Kernel Architecture:** Fused Stage-1 + upper-bound Triton GEMV (`B < 16`) and Tensor-Core Stage-1 (`B >= 16`), zero-loop GPU `argmax_exact` (no Python `for` loop, no `.item()` host sync, no `torch.unique`), batched GPU Stage-2 refinement, `B = 1` 1D fast path, and `collect_stats=False` production decode mode.

### Live Blackwell RTX PRO 6000 Benchmark (`[262144, 5376]`, `softcap = 30.0`)

| LM Head Variant | `B = 1` p50 (`ms`) | Speedup vs. Dense `bf16` | `B = 1` Tok/s | Prune (`B = 1` / `B = 100`) | Parity (`Q8` / `FP32`) | Transform Sidecar |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense `bfloat16` cuBLAS | `1.9094` | `1.000x` | `523.7` | — | — | `0 B` |
| `4-bit (4+4)` Rotated (`PCA-8 + Block-Hadamard`) | `2.1353` | `0.894x` | `468.3` | `63.51%` / `25.86%` | `100%` / `100%` | `8.21 MiB` |
| `5-bit (4+1)` Rotated (`PCA-8 + Block-Hadamard`) | `1.5284` | `1.249x` | `654.3` | `99.984%` (`42` surv) / `98.06%` | `100%` / `100%` | `8.21 MiB` |
| `5-bit (4+1)` Unrotated | `1.2863` | `1.484x` | `777.5` | `99.967%` (`87` surv) / `98.29%` | `100%` / `99%` | `0 B` |

**Engineering takeaway:** For maximum single-stream decode speed with zero extra weights, use **`5-bit (4+1)` Unrotated** (`1.286 ms`, `1.484x` faster than cuBLAS `bf16`, `38.2x` faster than our initial `49.08 ms` Triton implementation). When bit-exact `100/100` `FP32` parity is required alongside `Q8` parity, load [`checkpoints/weight_space_surgery/gemma4_lmhead_transform_5bit.safetensors`](../checkpoints/weight_space_surgery/gemma4_lmhead_transform_5bit.safetensors) (`1.528 ms`, `1.249x` vs. `bf16`).

---

## 2. Track 2 — Reversible `p-RoPE` & MLP Circuit Surgery + Layer-29 `Wagner` Probe

**Module:** [`darksnail/neuron_surgery.py`](../darksnail/neuron_surgery.py)  
**Pinned Sidecar:** [`checkpoints/weight_space_surgery/gemma4_neuron_surgery_patch.safetensors`](../checkpoints/weight_space_surgery/gemma4_neuron_surgery_patch.safetensors) (`24.66 KiB`)  
**Receipts:** [`neuron_surgery_receipt.json`](../results/ws_surgery_pillar4_overnight_20261221/neuron_surgery_receipt.json), [`qasper_n200_ablation_receipt.json`](../results/ws_surgery_pillar4_overnight_20261221/qasper_n200_ablation_receipt.json), [`qasper_n200_shielded_darksnail_ablation_receipt.json`](../results/ws_surgery_pillar4_overnight_20261221/qasper_n200_shielded_darksnail_ablation_receipt.json)

### Mechanism & Verified Invariants
- **`Gemma4ArchitectureGuard`:** Audits all `60` layers, verifying `10` Global layers and `10` `attention_k_eq_v` layers so surgery never corrupts shared `K = V` projections.
- **`p-RoPE` Semantic Localization:** Across held-out `allenai/qasper:train` answerable vs. unanswerable pairs (`24` pos / `15` neg, strictly deduplicated against LongBench `test`), **`93.82%` (`L29`), `92.41%` (`L35`), and `97.16%` (`L41`)** of contrastive query energy concentrates inside the 75% position-invariant `q_nope` subspace.
- **Bit-Exact Reversibility:** `SurgicalInterventionContext` applies `7` localized edits (`3` MLP column dampens, `3` `q_nope` subspace steers, `1` Layer-29 residual projection) from a `24.66 KiB` `.safetensors` patch (`patched_logit_max_delta = 0.625`) and restores the frozen backbone with **`revert_logit_max_err = 0.0`**.
- **Honest `n = 200` LongBench QASPER Findings:**
  - On unshielded `eager` `r = 5` (`39.905%` base), Track 2 surgery yielded a small positive directional lift (`40.352%`, `+0.447%`, `21W / 20L / 159T`, `p = 0.2335`).
  - Once DarkSnail's native Beltrami shielding + `block_sparse` routing was enabled (`46.281%` base), Track 2 surgery was statistically neutral/slightly negative (`45.441%`, `-0.840%`, `10W / 18L / 172T`, `p = 0.2947`).
  - The Two-Axis Layer-29 `WagnerAnswerabilityProbe` (`1.000` train AUROC) cut false abstentions sharply vs. the earlier single-axis probe (only `13 / 200` triggers vs. `~75%` previously), but on the concise `legacy` LongBench prompt those `13` triggers still yielded `0W / 5L / 195T` (`-1.523%`, `p = 0.0624`).

---

## 3. Track 3 — Automated Fine-Tuning (`Stiefel-LoRA`)

**Modules:** [`darksnail/auto_finetune.py`](../darksnail/auto_finetune.py), [`darksnail/synthetic_pomdp_curriculum.py`](../darksnail/synthetic_pomdp_curriculum.py), [`darksnail/gcs_fast_loader.py`](../darksnail/gcs_fast_loader.py)  
**Pinned Sidecars:** [`checkpoints/weight_space_surgery/gemma4_arc3_dsl_stageB1_offline_stiefel_lora.safetensors`](../checkpoints/weight_space_surgery/gemma4_arc3_dsl_stageB1_offline_stiefel_lora.safetensors) (`18.60 MiB`, Stage B1 64-step `91.0%` peak) & [`checkpoints/weight_space_surgery/gemma4_arc3_dsl_overnight_stiefel_lora.safetensors`](../checkpoints/weight_space_surgery/gemma4_arc3_dsl_overnight_stiefel_lora.safetensors) (`18.60 MiB`, Stage B2 80-step `90.0%` final)

`StiefelLoRALinear` constrains factor $A$ on the row-Stiefel manifold $A A^\top = I_r$ (`r x d_in`) via Riemannian tangent-projected landing + exact QR retraction (`max_stiefel_error <= 2.0e-5`), auto-skips `k_proj` on `attention_k_eq_v` Global layers, and initializes $B = 0$ for **exact `0.0` Step-0 homotopy** against the frozen backbone.

### 3.1 Loop B — Verifier-Gated Synthetic 5-Family POMDP DSL Synthesis + Shared-Prefix-Masked APEX (`n = 100` Held-Out Val)

**Receipt:** [`results/ws_surgery_pillar4_overnight_20261221/loopb_overnight_receipt.json`](../results/ws_surgery_pillar4_overnight_20261221/loopb_overnight_receipt.json)

Trained on `256` zero-leakage synthetic `64x64` grid-POMDP episodes (`family_weights = {"latch_guard": 2.0, "spatial_focus_hud": 1.6}`) across `L23..L59` (`14` adapters = `18.60 MiB`), evaluated on `100` balanced held-out validation episodes (`20` per mechanic family), with **Shared-Prefix-Masked APEX** (`apex_mask_shared_prefix = True`, masking valid shared prefixes so negative push targets only divergent erroneous suffixes) and on-policy self-play RLVR (`128` episodes):

| Stage (`n = 100` Held-Out Episodes) | Clean Pass Rate | Wilson 95% CI | Verified Rule Rate | `fluent_delta` | `spatial_focus_hud` | `cavity_subgoal` | `fluent_conservation` | `latch_guard` | Rollbacks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Step 0 (Frozen Base `gemma-4-31B-it`) | `49.0%` (`49/100`) | `[39.42%, 58.65%]` | `74.00%` | `90.0%` | `10.0%` | `85.0%` | `30.0%` | `30.0%` | — |
| Stage B1 (Offline APEX, `64` steps) | `91.0%` (`91/100`) | `[83.77%, 95.19%]` | `94.71%` | `100.0%` | `100.0%` | `95.0%` | `95.0%` | `65.0%` | `0 / 64` |
| Stage B2 (+On-Policy RLVR, `+16` steps) | `90.0%` (`90/100`) | `[82.56%, 94.48%]` | `94.18%` | `100.0%` | `100.0%` | `95.0%` | `95.0%` | `60.0%` | `0 / 16` |

- **Pinned Stage B1 (64-step offline APEX peak, `gemma4_arc3_dsl_stageB1_offline_stiefel_lora.safetensors`, `sha256:15fb647b`):** **`+42.0 pp` clean-pass gain (`49.0% -> 91.0%`, `[83.77%, 95.19%]`)** with completely non-overlapping 95% confidence intervals vs. Step 0 (`[39.42%, 58.65%]`), `94.71%` verified rule rate, `0 / 64` rollbacks, `100%` on `fluent_delta` & `spatial_focus_hud` (`+90.0 pp`), `95%` on `cavity_subgoal` & `fluent_conservation` (`+65.0 pp`), and **`65.0%` on `latch_guard` (`+35.0 pp`)** (verified Step-64 Stiefel fingerprint `1.474e-5` vs. receipt `1.477e-5`, diff `2.6e-8`).
- **Pinned Stage B2 (80-step final + on-policy RLVR, `gemma4_arc3_dsl_overnight_stiefel_lora.safetensors`, `sha256:83d83474`):** **`+41.0 pp` clean-pass gain (`49.0% -> 90.0%`, `[82.56%, 94.48%]`)**, `94.18%` verified rule rate, `0 / 80` rollbacks, `latch_guard 60.0%` (verified Step-80 Stiefel fingerprint `1.776e-5` vs. receipt `1.782e-5`, diff `5.9e-8`).

### 3.2 Loop A — Sparse-Attention Co-Adaptation & Depth-Stability Audit (`n = 200` LongBench QASPER)

**Receipts:** [`loopa_train_receipt.json`](../results/ws_surgery_pillar4_overnight_20261221/loopa_train_receipt.json), [`qasper_n200_ablation_receipt.json`](../results/ws_surgery_pillar4_overnight_20261221/qasper_n200_ablation_receipt.json), [`qasper_n200_shielded_darksnail_ablation_receipt.json`](../results/ws_surgery_pillar4_overnight_20261221/qasper_n200_shielded_darksnail_ablation_receipt.json)

1. **Empirical Confirmation of Depth-Dependent Gradient Instability (`arXiv:2611.27243v1`):**
   - Under `r = 5` sparse routing on `S = 2048` QASPER prompts, pre-clip gradient spikes appear systematically across early-to-mid Global layers: `L5–L17` (`3.97x–30.91x`), `L23` (`203.31` peak), and `L29` (`512.13` peak).
   - Restricting Loop A to the upper third (**`L35, L41, L47, L53, L59`**, `10` adapters = `13.28 MiB`) eliminated every gradient spike across all `24` steps (**max layer norm `1.91`**, mean norms `0.40–0.84`) while cutting held-out answer-span forward-KL by **`-21.9%`** (`0.3614 -> 0.2821`) via `build_answer_focused_loss_mask`.
2. **Full `n = 200` LongBench QASPER 5-Arm Ablation (`legacy`, `max_ctx = 6000`, `max_new_tokens = 64`):**

| Condition (`n = 200`, `google/gemma-4-31B-it` `bfloat16`) | Mean F1 | 95% Bootstrap CI | Delta vs. Shielded `r = 5` Base | W / L / T | Paired `p` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dense `r = 0` Ceiling | `49.997%` | `[44.89%, 55.23%]` | `+3.716%` | — | — |
| Unshielded `eager` `r = 5` Base (`v5` sidecar, no Beltrami) | `39.905%` | `[34.91%, 45.06%]` | `-6.376%` | — | — |
| Shielded DarkSnail `block_sparse` `r = 5` Base (`v5` + Beltrami) | `46.281%` | `[40.99%, 51.68%]` | `0.000%` | — | — |
| Shielded `r = 5` + Loop A `L35..L59` (`13.28 MiB`, `-21.9%` KL) | `46.051%` | `[40.73%, 51.45%]` | `-0.230%` | `7 / 11 / 182` | `0.5659` |
| Shielded `r = 5` + Track 2 Surgery (`24.66 KiB`, `0.0` revert) | `45.441%` | `[40.32%, 50.71%]` | `-0.840%` | `10 / 18 / 172` | `0.2947` |
| Shielded `r = 5` + Surgery + Loop A | `45.600%` | `[40.36%, 50.96%]` | `-0.681%` | `10 / 15 / 175` | `0.2145` |

**Honest conclusion:** DarkSnail's native Beltrami Outlier Shielding + physical `block_sparse` routing supplies the decisive **`+6.38 pp`** long-context retrieval gain (`39.91% -> 46.28%`, within `3.7 pp` of `50.00%` dense). Once shielded routing is active, neither lightweight contrastive surgery nor `13.28 MiB` `Stiefel-LoRA` KL distillation produces an additional statistically significant QASPER F1 lift (`182 / 200` ties for Loop A).

---

## 4. Pinned Sidecars & Reproducibility

Verified Pillar 4 delta-only sidecars are pinned in [`checkpoints/weight_space_surgery/SHA256SUMS.txt`](../checkpoints/weight_space_surgery/SHA256SUMS.txt) (`45.43 MiB` combined across `4` files):

| File | Size | Track & Purpose | Verified Receipt |
| :--- | :---: | :--- | :--- |
| `gemma4_lmhead_transform_5bit.safetensors` | `8.21 MiB` | Track 1: `5-bit (4+1)` Block-Hadamard + `PCA-8` LM-head transform | `1.528 ms` (`1.249x` vs. `bf16`), `100/100` `Q8` & `FP32` parity |
| `gemma4_neuron_surgery_patch.safetensors` | `24.66 KiB` | Track 2: Reversible `L29/35/41` `q_nope` + MLP surgery patch | `0.0` exact revert error, `92.4%–97.2%` `q_nope` energy |
| `gemma4_arc3_dsl_stageB1_offline_stiefel_lora.safetensors` | `18.60 MiB` | Track 3 / Loop B: Stage B1 64-step `L23..L59` `Stiefel-LoRA` peak (`sha256:15fb647b`) | `49.0% -> 91.0%` (`+42.0 pp`, `[83.77%, 95.19%]`) on `n = 100` held-out episodes |
| `gemma4_arc3_dsl_overnight_stiefel_lora.safetensors` | `18.60 MiB` | Track 3 / Loop B: Stage B2 80-step `L23..L59` `Stiefel-LoRA` final (`sha256:83d83474`) | `49.0% -> 90.0%` (`+41.0 pp`, `[82.56%, 94.48%]`) on `n = 100` held-out episodes |

To reproduce end-to-end on Google Colab (A100-80GB / H100 / RTX PRO 6000 / B200) or GCP Cloud Run GPU, run [`notebooks/darksnail_weight_space_surgery_overnight_colab.ipynb`](../notebooks/darksnail_weight_space_surgery_overnight_colab.ipynb).
