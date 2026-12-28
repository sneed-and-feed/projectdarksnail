# Project DarkSnail `v0.5.0` — Stall-Activated Goal Solver & Executable `@goal_*` VLM DSL

**Target Backbone:** Frozen **`google/gemma-4-31B-it`** (`bfloat16`, $L = 60$ `5:1` Local/Global layers, $d = 5376$, 25% `p-RoPE`) + pinned `v0.4.0` `SphericalForkJEPASidecar` / `VLJEPACallosalGate` (`19.84 MiB`) + in-notebook `v0.5.0` Goal-DSL `Stiefel-LoRA` (`14/14` global modules `L23..L59`, `18.60 MiB`).  
**Production Hardware:** GCP Cloud Run Jobs **NVIDIA RTX PRO 6000 Blackwell (`96 GiB`, `sm_120`)** via zero-tmpfs parallel GCS streaming (`gcs_sdk_parallel`, `58.25 GiB` directly to `cuda:0`, `tmpfs_delta_bytes = 2,732 B`).  
**Primary Modules:** [`darksnail/goal_distiller_v5.py`](../darksnail/goal_distiller_v5.py) (Option 3), [`darksnail/arc3_system2.py`](../darksnail/arc3_system2.py) (Option 4 executable `@goal_*` compiler), [`darksnail/arc3.py`](../darksnail/arc3.py) (stall-activated fallback wiring), [`darksnail/synthetic_pomdp_curriculum.py`](../darksnail/synthetic_pomdp_curriculum.py) (`generate_goal_dsl_curriculum`), [`notebooks/darksnail_v05_goal_solver_colab.ipynb`](../notebooks/darksnail_v05_goal_solver_colab.ipynb).  
**Verified Receipts & Pinned Sidecars:** [`results/v05_goal_solver_rtx6000_20261228/`](../results/v05_goal_solver_rtx6000_20261228/) & [`checkpoints/goal_dsl_v05/SHA256SUMS.txt`](../checkpoints/goal_dsl_v05/SHA256SUMS.txt).

---

## 1. Executive Summary

DarkSnail `v0.5.0` breaks past the `69 / 183` ARC-AGI-3 solve ceiling established in `v0.3.0` and `v0.4.0` through two strictly domain-general, zero-leakage (`ARC3_INTEGRITY_MANIFEST` compliant: zero game-ID branching, zero environment-source inspection) architectural upgrades:

- **Option 3 — Stall-Activated Relational Goal Solver (`darksnail/goal_distiller_v5.py`):** Activates strictly when a level stalls (`v05_stall_step_threshold = 240` steps or `v05_stall_reset_threshold = 6` resets), guaranteeing bit-identical zero-regression execution on all already-solved levels while arming stalled levels with cross-level relational goal distillation (`CrossLevelRelationalGoalDistiller`), cross-reset backward dead-basin closure (`CrossResetPrefixTabu`), `D4` orbit action deduplication (`ActionEquivalencePruner`), and guided multi-step beam search (`StallGuidedBeamPlanner`).
- **Option 4 — Executable `@goal_*` VLM DSL & Goal-DSL `Stiefel-LoRA` (`darksnail/arc3_system2.py`):** Upgrades multimodal System-2 from emitting passive action hints to synthesizing 6 verifiable, executable `@goal_*` distance predicates (`@goal_clear`, `@goal_contact`, `@goal_match_color_count`, `@goal_merge`, `@goal_align_bbox`, `@goal_sequence`), validated against prior wins and controllability before compiling directly into `StallGuidedBeamPlanner`'s heuristic — backed by a 30-step `Stiefel-LoRA` adapter (`68.3% -> 80.0%` held-out clean pass across all 6 families) and the pinned `v0.4.0` `VLJEPACallosalGate`.

In the Stage 2 full 25-game (`183`-level, `ARC3_SEED = 0`, `max_actions = 1000`) 4-arm paired ablation on Cloud Run NVIDIA RTX PRO 6000:

- **Monotonic Zero-Regression Ladder (`69 -> 70 -> 71 / 183` Levels, `0` Regressions Across All 25/25 Games):**
  - **Arm A (`v0.4` CPU Baseline):** `69 / 183` (`37.70%`), `5 / 25` wins, `22.7440%` Official RHAE (`237.17s`).
  - **Arm B (`v0.5` Option 3 CPU):** **`70 / 183` (`38.25%`, `+1` level)**, `5 / 25` wins, **`22.7485%` RHAE** (`388.10s`) — cracks **`sc25` L3 (`2/6 -> 3/6`, L2 accelerated `517 -> 400`, L3@787)** with `0` VLM calls.
  - **Arm C (`v0.5` Option 3 + Option 4 Zero-Shot Gemma-4-31B):** **`71 / 183` (`38.80%`, `+2` levels)**, `5 / 25` wins, **`22.7488%` RHAE**, `161` VLM calls, peak `15` verified `@goal_*` rules across `12` games (`728.90s`) — achieves DarkSnail's **first-ever live Gemma-4-31B solve on `ar25` L2 (`1/8 -> 2/8`, L2@933)**.
  - **Arm D (`v0.5` Full + Goal-DSL `Stiefel-LoRA`):** **`71 / 183` (`38.80%`, `+2` levels)**, `5 / 25` wins, highest Official RHAE of all arms (**`22.7494%`**, `3` RHAE wins / `0` losses vs. Arm A), **`159` VLM calls (`-29.3%` vs. `225` in `v0.3.0`/`v0.4.0` Arm B)**, `740.93s` (**`-28.3%` faster than `v0.3.0` `1,033.45s`**) — cracks `ar25` L2 (`L2@953`) with **25% fewer VLM calls (`9` vs. `12`)** while keeping `tu93` L3 at `494` actions (vs. `529` in Arm C) and holding `1.192e-7` JEPA radial drift over `19,368` forks.

```mermaid
flowchart TD
    F["64x64 16-Color Grid (H_clock + H_nope)"] --> S1["Symbolic Core (ContactGraphSheaf + TropicalStateLatchSheaf + SE(2) x FSA)"]
    S1 -- "Normal Progress (Zero Regression)" --> ACT["Action Execution (5/5 Canonical Wins Bit-Identical, 0 VLM Calls)"]
    S1 -- "Stall Guard (>=240 Steps or >=6 Resets)" --> O3["Option 3: darksnail/goal_distiller_v5.py"]
    O3 --> GD["CrossLevelRelationalGoalDistiller (10 Win-Predicate Families -> H_goal in [0, 1])"]
    O3 --> TABU["CrossResetPrefixTabu (Empirical Timer Budget + Backward Dead-Basin Closure)"]
    O3 --> PRUNE["ActionEquivalencePruner (D4 Orbit Dedup + Mixed-Board Click-Flood Cap)"]
    O3 --> GATE["Pinned v0.4 VLJEPACallosalGate (tau_wake=0.58905, p95 drift=0.89711)"]
    GATE -- "Selective Wake" --> VLM["Option 4: Gemma-4-31B + v0.5 Goal-DSL Stiefel-LoRA (68.3% -> 80.0%)"]
    VLM --> VER["verify_goal_predicate (Prior-Win + Controllability Check on 6 @goal_* Schemas)"]
    VER --> COMP["compile_executable_goal_heuristic (Weighted Verified Distance H_vlm)"]
    GD --> BEAM["StallGuidedBeamPlanner (Fused H_goal + H_vlm + Tabu + H=6 JEPA Lookahead)"]
    TABU --> BEAM
    PRUNE --> BEAM
    COMP --> BEAM
    BEAM --> ACT
```

---

## 2. Option 3 — Stall-Activated Relational Goal Solver (`darksnail/goal_distiller_v5.py`)

All Option 3 components operate strictly behind a **Stall-Activated Fallback Guard** in [`darksnail/arc3.py`](../darksnail/arc3.py) (`enable_v05_stall_solver = True`, `v05_stall_step_threshold = 240`, `v05_stall_reset_threshold = 6`). Whenever a level is being solved smoothly by the core symbolic solver, Option 3 stays inert (`stall_activations == 0`), guaranteeing bit-exact zero-regression parity on solved levels (`16` total stall activations across the 25-game benchmark).

1. **`CrossLevelRelationalGoalDistiller`:** Records `(F_init, F_before_win, action, F_win)` win transitions across completed levels $1 \dots k$ using fast pure-NumPy `RelationalGridSummary` descriptors (`extract_relational_grid_summary`), induces 100%-consistent universal win predicates across 10 relational predicate families (`color_eliminated`, `color_count_decreased`, `component_contact`, `centroid_docking`, `subpanel_match`, `component_count_reduced`, `bbox_containment`, `ego_reach_rare_color`, plus symmetry and span checks) filtered for non-vacuous initialization and controllability, and compiles a fast normalized distance heuristic `H_goal(frame_nope)` in $[0, 1]$ with `H_goal(F_win) = 0.0`.
2. **`CrossResetPrefixTabu`:** Tracks empirical `observed_timer_limit` and `remaining_clock_budget` across `GAME_OVER` / level resets, executes backward dead-basin closure over observed transition edges so recurrent trap prefixes are pruned, and rotates UCB-Tabu frontiers onto untried sibling branches while guaranteeing the last legal exit from `init_hash` is never banned.
3. **`ActionEquivalencePruner`:** Deduplicates redundant `ACTION6` click candidates via `(color, shape, D4-orbit)` equivalence classes and detects mixed-board click flooding on stalled levels.
4. **`StallGuidedBeamPlanner`:** Runs depth-bounded forward beam search (`depth <= 6`) combining observed transition edges with learned forward operators, minimizing the fused relational + VLM executable heuristic with `CrossResetPrefixTabu` penalties and optional `H = 6` `SphericalForkJEPASidecar` rollout lookahead.

---

## 3. Option 4 — Executable `@goal_*` VLM DSL & Goal-DSL `Stiefel-LoRA`

### 3.1 Six Verifiable `@goal_*` Primitives (`darksnail/arc3_system2.py`)

When `goal_dsl_mode = True` (`--enable-vlm-goal-dsl`), `Arc3System2Bridge` switches to `GOAL_DSL_SYSTEM_PROMPT` (`enable_thinking = False`, `max_new_tokens = 48`, 1-prefill fix active) and synthesizes executable distance predicates across 6 domain-general schemas:

| Predicate Schema | Executable Distance Semantics (`eval_goal_predicate_distance`) | Verification Gate (`verify_goal_predicate`) |
| :--- | :--- | :--- |
| `@goal_clear(color=C)` | Normalized pixel count of color `C` relative to level start ($0.0$ when eliminated). | Must be present in `F_init`, eliminated/reduced on `F_win`, and controllable. |
| `@goal_contact(color_a=C1, color_b=C2)` | Normalized minimum Chebyshev bounding-box gap between components of `C1` and `C2`. | Components must touch on `F_win` (gap $\le 1$) and move closer along observed play. |
| `@goal_match_color_count(color_a=C1, color_b=C2)` | Normalized count discrepancy between `C1` and `C2` pixels. | Counts must equalize on `F_win` from a non-zero initial discrepancy. |
| `@goal_merge(color=C)` | Normalized excess 4-connected component count $\beta_0(C) - 1$ toward a single component. | Must merge on `F_win` from `beta_0(C) > 1` at initialization. |
| `@goal_align_bbox(color_a=C1, color_b=C2)` | Normalized centroid / bounding-box overlap alignment error between `C1` and `C2`. | Alignment error must drop to near zero on `F_win` with non-vacuous start. |
| `@goal_sequence(first_color=C1, then_color=C2)` | Two-stage gated progress metric: tracks `C1` completion before activating `C2`. | Both stages must satisfy ordered causal progress across prior wins. |

Every candidate `@goal_*` predicate must pass `verify_goal_predicate` against prior win transitions and live controllability checks before `compile_executable_goal_heuristic` compiles it into a callable heuristic injected directly into `StallGuidedBeamPlanner`; unverified or hallucinated predicates are strictly rejected (`0` effect on search).

### 3.2 In-Notebook `v0.5.0` Goal-DSL `Stiefel-LoRA` Training ([`v05_goal_lora_train_receipt.json`](../results/v05_goal_solver_rtx6000_20261228/v05_goal_lora_train_receipt.json))

Trained strictly on zero-leakage procedural synthetic episodes (`generate_goal_dsl_curriculum` in [`darksnail/synthetic_pomdp_curriculum.py`](../darksnail/synthetic_pomdp_curriculum.py): `360` train = `60` per family, `60` held-out val = `10` per family) on RTX PRO 6000 (`14` global modules `L23..L59`, rank `16`, `30` steps @ `batch_episodes = 12`, `max_negatives = 12` shared-prefix-masked APEX, **`0 / 30` rollbacks**, `849.26s` / `14.15 min`, **`peak_vram_gib = 60.828 / 96 GiB`**, `use_cache_restored = true`, `max_stiefel_error <= 2.01e-5`):

- **Loss Convergence:** `val_loss_after: 0.23441 -> 0.02981`, `nll_loss: 0.31613 -> 0.00015`, `apex_neg_loss: 0.69315 -> 0.20364`.
- **Overall Held-Out `n = 60` Gain:** Clean pass rate lifted **`68.3%` (`41/60`, Wilson 95% CI `[55.77%, 78.69%]`) -> `80.0%` (`48/60`, CI `[68.22%, 88.17%]`, `+11.7 pp`)**; verified rule rate lifted **`74.4% -> 83.3%`** (rejected rules cut `21 -> 12`, `100.0%` parse rate).

| Held-Out `@goal_*` Family (`n = 10` Each) | Step-0 Zero-Shot Clean Pass | `v0.5` Goal-LoRA Clean Pass | Delta | Verified Rule Rate (`Step-0 -> LoRA`) |
| :--- | :---: | :---: | :---: | :---: |
| `goal_clear` | `100.0%` (`10/10`) | `100.0%` (`10/10`) | `0.0 pp` | `100.0% -> 100.0%` |
| `goal_contact` | `80.0%` (`8/10`) | `100.0%` (`10/10`) | `+20.0 pp` | `81.8% -> 100.0%` |
| `goal_sequence` | `60.0%` (`6/10`) | `100.0%` (`10/10`) | `+40.0 pp` | `78.9% -> 100.0%` |
| `goal_match_color_count` | `90.0%` (`9/10`) | `90.0%` (`9/10`) | `0.0 pp` | `90.9% -> 90.0%` |
| `goal_merge` | `10.0%` (`1/10`) | `30.0%` (`3/10`) | `+20.0 pp` | `38.9% -> 61.1%` |
| `goal_align_bbox` | `70.0%` (`7/10`) | `60.0%` (`6/10`) | `-10.0 pp` | `76.9% -> 71.4%` |
| **Aggregate (`n = 60`)** | **`68.3%` (`41/60`)** | **`80.0%` (`48/60`)** | **`+11.7 pp`** | **`74.4% -> 83.3%`** |

---

## 4. Stage 2 Production Cloud Run RTX PRO 6000 4-Arm Paired Ablation

Executed end-to-end via [`notebooks/darksnail_v05_goal_solver_colab.ipynb`](../notebooks/darksnail_v05_goal_solver_colab.ipynb) on GCP Cloud Run Jobs (**NVIDIA RTX PRO 6000 Blackwell `96 GiB`**, `SMOKE_TEST = false`, `ARC3_SEED = 0`, `max_actions = 1000`, `25` games / `183` levels, `elapsed_sec = 4,108.72s` [`68.5 min`], `gcs_sdk_parallel` `62.55 GB` direct-to-VRAM load at `53.92 MB/s` in `1,106.27s`, `tmpfs_delta_bytes = 2,732 B`).

### 4.1 Full 25-Game 4-Arm Paired ARC-AGI-3 Ladder ([`four_arm_v05_ablation_receipt.json`](../results/v05_goal_solver_rtx6000_20261228/four_arm_v05_ablation_receipt.json))

| Arm (`ARC3_SEED = 0`, `25` Games, `183` Levels, `max_actions = 1000`) | Levels Solved | Level % | Full Wins (`/ 25`) | 5-Win Guard | Official RHAE (%) | VLM Calls | Peak Verified `@goal_*` (End) | Live JEPA Forks (Max Radial Drift) | Wall Time (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm_a_v04_cpu_baseline` (`v0.4` CPU Baseline) | `69 / 183` | `37.70%` | `5 / 25` | PASS | `22.7440%` | `0` | `0` (`0`) | — | `237.17` |
| `arm_b_v05_option3_cpu` (`v0.5` Option 3 CPU) | `70 / 183` (`+1`) | `38.25%` | `5 / 25` | PASS | `22.7485%` | `0` | `0` (`0`) | — | `388.10` |
| `arm_c_v05_zeroshot_vlm_goal_dsl` (`v0.5` Opt3+Opt4 Zero-Shot Gemma-4) | `71 / 183` (`+2`) | `38.80%` | `5 / 25` | PASS | `22.7488%` | `161` | `15` / `12` games (`6`) | `19,375` (`1.192e-7`) | `728.90` |
| `arm_d_v05_goal_lora_full` (`v0.5` Full + Goal-DSL `Stiefel-LoRA`) | `71 / 183` (`+2`) | `38.80%` | `5 / 25` | PASS | `22.7494%` | `159` (`-29.3%`) | `12` / `12` games (`4`) | `19,368` (`1.192e-7`) | `740.93` (`-28.3%` vs. `v0.3.0`) |

### 4.2 Verified Per-Game Breakthroughs & Paired Statistics

- **Zero Regressions Across All 25/25 Games & All 4 Arms:** All 5 canonical full wins (`cn04` `6/6` @ `186a`, `re86` `8/8` @ `611a`, `sb26` `8/8` @ `124a`, `sk48` `8/8` @ `498a`, `tr87` `6/6` @ `216a`) remain bit-for-bit identical with `0` VLM calls.
- **Breakthrough #1 — `sc25` (`2/6 -> 3/6`, Option 3 CPU):** In Arm A, `sc25` finishes `2/6` (`L1@141, L2@517`, RHAE `0.3128`). In Arms B, C, and D, `CrossLevelRelationalGoalDistiller` + `StallGuidedBeamPlanner` accelerates L2 (`517 -> 400`) and solves **L3 at step `787`** (`RHAE 0.3128 -> 0.4132`, `0` VLM calls).
- **Breakthrough #2 — `ar25` (`1/8 -> 2/8`, First-Ever Live Gemma-4-31B Solve):** Both CPU arms (A and B) stop at `1/8` (`L1@172`, RHAE `0.0961`). Activating Option 4 (`Arc3System2Bridge(goal_dsl_mode = True)` + `v0.4` `SphericalForkJEPASidecar` / `VLJEPACallosalGate`) compiles verified `@goal_*` heuristics on L2 (`2` verified rules in Arm C, `1` in Arm D) and solves **`ar25` L2** (`L2@933`, RHAE `0.1201`, `12` VLM calls in Arm C; `L2@953`, RHAE `0.1189`, **`9` VLM calls [`-25%`]** in Arm D).
- **Efficiency & RHAE Edge of Goal-DSL `Stiefel-LoRA` (Arm D vs. Arm C & Arm A):** Arm D holds `tu93` L3 at `494` actions (`RHAE 0.9058`, matching Arm B) vs. Arm C's `529` (`RHAE 0.8900`), giving Arm D the highest Official RHAE across all 4 arms (**`22.7494%`**, `3` RHAE wins / `0` losses vs. Arm A; paired Arm D vs. Arm A levels: `+2` [`2W / 0L / 23T`, exact McNemar $p = 0.50$, Wilcoxon $p = 0.157$, bootstrap 95% CI `[0.0, 0.2]`]; Arm D vs. Arm B: `+1` level [`ar25`], `+0.0009%` RHAE).

![DarkSnail v0.5 Stall-Activated Goal Solver 4-Arm Diagnostics](../results/v05_goal_solver_rtx6000_20261228/v05_goal_solver_diagnostics.png)

---

## 5. Honest Scientific Discussion: What Worked & What Remains Open

### What Worked Cleanly
1. **Stall-Activated Isolation Eliminates Regression Risk:** Gating Option 3 + Option 4 strictly behind `v05_stall_step_threshold = 240` / `v05_stall_reset_threshold = 6` delivered monotonic gains (`69 -> 70 -> 71 / 183`) with `0` regressions across all 25 games and bit-identical trajectories on all 5 canonical wins.
2. **Executable Goal Predicates Outperform Passive Action Priors:** Shifting Gemma-4-31B from emitting passive action biases (`v0.3.0`/`v0.4.0`, `69 / 183`) to emitting verifiable `@goal_*` distance functions compiled into `StallGuidedBeamPlanner` produced DarkSnail's first live VLM-driven ARC-AGI-3 solve (`ar25` L2) while keeping VLM calls `-29.3%` below `v0.3.0` (`159` vs. `225`) via the pinned `v0.4.0` `VLJEPACallosalGate`.
3. **In-Notebook Goal-DSL `Stiefel-LoRA` Converged Cleanly Inside `61 GiB` VRAM:** 30 verifier-gated APEX steps (`0/30` rollbacks) lifted held-out 6-family `@goal_*` clean pass `+11.7 pp` (`68.3% -> 80.0%`), reduced live `ar25` VLM calls by `25%` (`12 -> 9`), and achieved the highest Official RHAE (`22.7494%`) with full KV-cache restoration (`use_cache_restored = true`).

### What Remains Open
1. **Statistical Power & Remaining Unsolved Games:** A `+2`-level gain (`69 -> 71 / 183`, `2W / 0L / 23T`) is cleanly zero-regression and mechanistically attributed (`sc25` L3 to Option 3, `ar25` L2 to Option 4), but reaches McNemar $p = 0.50$; cracking additional multi-stage puzzles will require deeper macro-option synthesis beyond `depth = 6` beam search.
2. **Harder Spatial Predicates (`goal_merge`, `goal_align_bbox`):** While `goal_clear`, `goal_contact`, and `goal_sequence` hit `100%` held-out clean pass after `v0.5` Goal-LoRA, `goal_merge` (`30%` clean pass, `61.1%` verified rule rate) and `goal_align_bbox` (`60%`) remain the hardest primitives — pointing directly toward richer multi-component spatial curricula and multi-step subgoal chaining in `v0.6`.

---

## 6. Pinned Sidecar Provenance & Reproduction

### 6.1 SHA-256 Checksums ([`checkpoints/goal_dsl_v05/SHA256SUMS.txt`](../checkpoints/goal_dsl_v05/SHA256SUMS.txt))

| Sidecar Artifact | Size | Role & Verified Metrics | SHA-256 Digest |
| :--- | :---: | :--- | :--- |
| [`checkpoints/goal_dsl_v05/gemma4_arc3_v05_goal_dsl_stiefel_lora.safetensors`](../checkpoints/goal_dsl_v05/gemma4_arc3_v05_goal_dsl_stiefel_lora.safetensors) | `19,501,640 B` (`18.60 MiB`) | `v0.5.0` Goal-DSL `Stiefel-LoRA` (`14` global modules `L23..L59`, `68.3% -> 80.0%` held-out 6-family clean pass, `0/30` rollbacks, `max_stiefel_error <= 2.01e-5`) | `fd4c5a98238606be649f2c629535dae3c92adca929d899b36c1251626f66cae2` |
| [`checkpoints/jepa_v04/spherical_fork_jepa_v04_wide.safetensors`](../checkpoints/jepa_v04/spherical_fork_jepa_v04_wide.safetensors) | `20,805,100 B` (`19.84 MiB`) | Pinned `v0.4.0` wide `SphericalForkJEPASidecar` + calibrated `VLJEPACallosalGate` (`tau_wake = 0.58905`, `drift_risk_threshold = 0.89711`, `1.192e-7` drift) | `2c0a3ee5d655212a7d19761fd1e8f9d5d968c6306fac3f9943e6987db7dfbb64` |

### 6.2 Reproduction Commands

```bash
# 1. Verify pinned sidecar checksums and v0.5.0 unit & integrity tests
sha256sum -c checkpoints/goal_dsl_v05/SHA256SUMS.txt
pytest tests/test_v05_goal_solver.py tests/test_jepa_sidecar_v04.py tests/test_arc3_system2.py tests/test_arc3_system2_r4.py -q

# 2. Headless Cloud Run / Colab full 25-game 4-arm reproduction (notebooks/darksnail_v05_goal_solver_colab.ipynb)
python scripts/gcp_gpu_runner/run_headless_notebook.py \
  --notebook notebooks/darksnail_v05_goal_solver_colab.ipynb \
  --model-dir /mnt/models/gemma-4-31B-it \
  --output-dir results/darksnail_v05_goal_repro \
  --param ARC3_SEED=0 \
  --param GCS_MODEL_URI=gs://darksnail-gpu-gen-lang-client-0071781906/gemma-4-31B-it

# 3. Standalone CLI evaluation for Arm B (CPU Option 3, 70/183) and Arm D (Full v0.5.0, 71/183)
python scripts/evaluate_darksnail_arc3.py --condition darksnail_v2_arc3 \
  --system2-mode symbolic_offline --enable-v05-stall-solver --seed 0 --max-actions 1000

python scripts/evaluate_darksnail_arc3.py --condition darksnail_v2_arc3 \
  --gemma4-model /mnt/models/gemma-4-31B-it \
  --stiefel-lora checkpoints/goal_dsl_v05/gemma4_arc3_v05_goal_dsl_stiefel_lora.safetensors \
  --enable-jepa-sidecar --jepa-checkpoint checkpoints/jepa_v04/spherical_fork_jepa_v04_wide.safetensors \
  --enable-vljepa-gate --enable-v05-stall-solver --enable-vlm-goal-dsl \
  --system2-mode multimodal --system2-policy retrodiction_compiler --seed 0 --max-actions 1000
```
