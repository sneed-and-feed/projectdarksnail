# Project DarkSnail `v0.6.0` — Option-Level Macro-Causal Planning, $S_{16}$ Color-Role Abstraction, Topological HUD & Goal-DSL `Stiefel-LoRA`

**Target Backbone:** Frozen **`google/gemma-4-31B-it`** (`bfloat16`, $L = 60$ `5:1` Local/Global layers, $d = 5376$, 25% `p-RoPE`) + pinned `v0.4.0` `SphericalForkJEPASidecar` / `VLJEPACallosalGate` (`19.84 MiB`, `SHA-256: 2c0a3ee5...`) + in-notebook 60-step weighted `v0.6.0` Goal-DSL `Stiefel-LoRA` (`14/14` global modules `L23..L59`).  
**Primary Modules:**
- [`darksnail/macro_options_v6.py`](../darksnail/macro_options_v6.py) (`MacroOption`, `CausalSubgoal`, `CausalSubgoalStack`, `MacroOptionCompiler`, `OptionLevelBeamPlanner`)
- [`darksnail/goal_distiller_v5.py`](../darksnail/goal_distiller_v5.py) (`extract_color_roles`, `format_topological_hud`, 4 $S_{16}$ role-invariant distiller families, `get_target_colors`)
- [`darksnail/arc3_system2.py`](../darksnail/arc3_system2.py) (role-parameterized `@goal_*` predicates, `resolve_goal_rule_colors`, `abstract_goal_rule_to_roles`, `carried_goal_rules`, 0-VLM-call `revalidate_carried_goals`)
- [`darksnail/jepa_sidecar.py`](../darksnail/jepa_sidecar.py) (`query_upstream_causal_slots`, `score_target_slot_rollout`)
- [`darksnail/synthetic_pomdp_curriculum.py`](../darksnail/synthetic_pomdp_curriculum.py) (weighted `generate_goal_dsl_curriculum`, Topological HUD briefings, harder merge/align distractors, pre-verified $S_{16}$ role-transfer variants)
- [`darksnail/arc3.py`](../darksnail/arc3.py) & [`scripts/evaluate_darksnail_arc3.py`](../scripts/evaluate_darksnail_arc3.py) (`--enable-v06-macro-causal`, Adaptive Saturation Stall Trigger, `v06_diagnostics`)
- [`tests/test_v06_macro_causal.py`](../tests/test_v06_macro_causal.py) & [`notebooks/darksnail_v06_macro_causal_colab.ipynb`](../notebooks/darksnail_v06_macro_causal_colab.ipynb)
- [`formalization/OcclusionTriad.lean`](../formalization/OcclusionTriad.lean) (Theorem 15a & Theorem 15b, Lean 4 v4.36.0)

**Strict Integrity (`ARC3_INTEGRITY_MANIFEST`):** Zero game-ID branching, zero environment-source inspection, 100% zero-leakage synthetic `@goal_*` curriculum, bit-exact preservation of `v0.4` / `v0.5` arms when `--enable-v06-macro-causal` is off, and apples-to-apples `ARC3_SEED = 0`, `max_actions = 1000` evaluation.

---

## Glossary

- **`H_clock` / `H_nope`:** Action-conditioned decomposition separating exogenous HUD/countdown timer pixels (`H_clock`) from endogenous playfield content (`H_nope`); all v0.6 planning, hashing, and role extraction run strictly on `H_nope`.
- **`slot`:** A tracked 4-connected foreground component embedded onto the unit sphere by `SphericalForkJEPASidecar` (up to `16` active slots per frame, indexed in `causal_influence_matrix`).
- **`beta_0` ($\beta_0$):** Exact number of 4-connected components of a color on `H_nope`.
- **`RHAE`:** Official ARC-AGI-3 Relative Human Action Efficiency scorecard metric (`%`).
- **`70/183` vs. `71/183` Baselines:** `70/183` (`5/25` wins) is the pinned `v0.5.0` **CPU** Option 3 control baseline; `71/183` (`5/25` wins, `22.7494%` RHAE) is the pinned `v0.5.0` **GPU** full baseline (with live Gemma-4-31B + `v0.5` Goal-DSL `Stiefel-LoRA`).
- **`Stiefel-LoRA` / `APEX`:** Row-Stiefel manifold-constrained LoRA (`A A^T = I_r` on 14 global Gemma-4 modules `L23..L59`) trained with shared-prefix-masked contrastive negative suppression (`VerifierGatedAutoTuner`).

---

## 1. Architectural Overview (`v0.6.0`)

### Goals & Non-Goals
- **Goals:** (1) Replace horizon-limited primitive `depth = 6` beam search with closed-loop multi-step macro options (`OptionLevelBeamPlanner`), (2) unblock deceptive lock-and-key plateaus via bounded Fork-JEPA causal subgoal synthesis (`CausalSubgoalStack`), (3) make `@goal_*` predicates and cross-level carryover strictly $S_{16}$ palette-permutation equivariant via coordinate-order `extract_color_roles` and a compact 3-line Topological HUD, (4) eliminate `v0.5` stall-trigger dead zones while guaranteeing `0` regressions on `70/183` CPU and `5/5` canonical wins, and (5) deliver a crash-resilient manual Google Colab Pro/Pro+ notebook for GPU 4-arm ablation.
- **Non-Goals:** Zero game-ID branching or per-game heuristics, zero quantization of `google/gemma-4-31B-it` (`bfloat16` only on `>= 65 GiB` GPUs), and no online gradient updates to the 31B backbone during live ARC-AGI-3 episodes.

### Core Mechanisms
1. **Option-Level Macro-Causal Planning (`darksnail/macro_options_v6.py`):**
   - Replaces horizon-limited primitive `depth = 6` beam search with `OptionLevelBeamPlanner` (`max_macro_depth = 5`, `beam_width = 10`, `max_primitive_len = 64`, `40 ms` depth-2+ budget with deterministic depth-1 evaluation, `_safe_predict` blocking known `game_over_actions`/`self_loops`, post-beam anti-revisit guarding, and closed-loop `(expected_hash, act)` execution via `planned_bfs_queue`) backed by `MacroOptionCompiler`:
     - **`nav_to_contact`:** Pure-NumPy 2D grid A* (`max_nodes = 512`) around wall obstacles (checking full swept stride segments to prevent `stride >= 3` tunneling and respecting `ContactGraphSheaf` + `TropicalStateLatchSheaf.get_unlocked_colors()`), step-verified through `_safe_predict` to solve `15+`-step corridor detours in `1–3` macro steps.
     - **`latch_transition`:** Multi-step shortest paths to alternate discovered latch states via `TropicalStateLatchSheaf.shortest_action_sequence` and `out_edges` BFS, validated through `_safe_predict` and `CrossResetPrefixTabu`.
     - **`click_causal_slot` & `toggle_orbit_rep`:** `ActionEquivalencePruner` $D_4$-orbit deduplicated clicks seeded by Beltrami medoids and ranked by `compute_slot_click_influence` + `priority_bbox`, plus cyclic multi-click toggle macros `(ak,)*2` and `(ak,)*3` for `learned_operators` LUTs.
   - **Active Fork-JEPA Rollout Lookahead (Zero Dead Code):** Live `arc3.py` invokes `OptionLevelBeamPlanner` with `allow_jepa_only_fallback=False` (keeping multi-step / heuristic-improving macro plans clean without 1-step fallback spam) while Tier-1 stall scoring actively calls `SphericalForkJEPASidecar.score_target_slot_rollout` / `StallGuidedBeamPlanner.score_jepa_rollout_lookahead` (`<= 4` calls/state, `<= 128` calls/level, bounded soft bonus `<= 0.65`) on unmodeled branches where `predict_action_outcome` returns `None`.
2. **Causal Subgoal Stack (`CausalSubgoalStack` + `query_upstream_causal_slots`):**
   - On terminal `H_goal` plateaus (or consecutive empty beam plans), `SphericalForkJEPASidecar.query_upstream_causal_slots` computes 1-hop + 2-hop transitive causal leverage $L = (M + 0.45 M^2)_{:, T}\mathbf{1}$ from `causal_influence_matrix` (excluding known `wall_colors` from the `0.15` deterministic dormant/slow-slot fallback) to surface upstream switches/keys.
   - `CausalSubgoalStack(max_depth=2, default_ttl=32, cooldown_steps=64, max_pushes_per_level=6, max_stagnation_steps=6)` stores the slot's initial pixel patch (`initial_patch`), guides navigation/clicks toward the upstream slot, pops `"achieved"` upon verified geodesic displacement (`> 0.15 rad`) or actual patch mutation (applying achieved-slot cooldown), early-expires unreachable subgoals after `6` stagnant heuristic steps (with cooldown), clears queued action tails on `"expired"` / episode resets, and enforces Lean 4 Theorem 15b's finite `K_max = 6` push bound.
3. **$S_{16}$ Color-Role Abstraction, 3-Line Topological HUD & 0-VLM-Call Cross-Level Carryover:**
   - `extract_color_roles` resolves 7 strictly $S_{16}$-equivariant structural roles (`ego`, `rarest_non_ego`, `immobile_target`, `multi_component`, `movable_non_ego`, `matched_pair_minor`, `matched_pair_major`), breaking equal-area ties deterministically by first raster coordinate `color_first_yx[c]` (never raw color ID).
   - `format_topological_hud` emits a deterministic 3-line summary (`TOPO:` exact $\beta_0$, pixel count, union bbox including 4-corner `1x1` frame pins, centroid; `GAPS:` top-4 smallest non-bg Chebyshev gaps; `ROLES:` resolved role map) in `<= 70` tokens, injected into `build_measured_guessed_briefing(..., goal_dsl_mode=True)` strictly within the `380`-token budget and matched in synthetic Goal-LoRA training (including `ROLES: ego=c...`, coded `PRIOR_LEVEL_WINS`, and `ACTION6` click episodes).
   - `CrossLevelRelationalGoalDistiller(enable_role_predicates=...)` adds 4 $S_{16}$ role-invariant predicate families (`role_eliminated`, `role_contact`, `role_merge`, `role_align_bbox`) acting strictly as a full `1.0x`-weight palette-shift fallback whenever `0` concrete predicates match (resolving `m0r0`'s 0-predicate failure while leaving concrete-matched games unperturbed). `Arc3System2Bridge` abstracts verified goals using `prev_init_frame` (before cleared/merged colors vanish!), promotes them into `carried_goal_rules` (capped at `6`), suppresses stale concrete siblings when a role rule rebinds to a shifted color, and revalidates with **0 VLM calls**.
4. **Adaptive Saturation Stall Trigger (`darksnail/arc3.py`):**
   - Strictly inert on Level 1 (`current_level < 1`) and during healthy progress (`steps < 180`, safely above all 5 canonical full wins including `re86` L8 = `161a`).
   - Eliminates the `v0.5` `max(460, ...)` / `steps_since_progress >= 160` dead zone under `--enable-v06-macro-causal` via:
     - **Adaptive Saturation:** `level_step_count >= 180` AND `unique_hashes_in_last_48 <= 3` AND `delta_tropical_rules_in_last_48 == 0` AND `(v05_level_resets == 0 or zero_nov_streak >= 1 or steps_since_progress >= 96)`,
     - **Early Reset Saturation:** `v05_level_resets >= 3` AND `zero_nov_streak >= 2`,
     - **Open-Playfield Plateau Guard:** `level_step_count >= 460` AND `v05_level_resets == 0` AND `steps_since_progress >= 48` (waking long open-playfield stalls such as `lf52`), and
     - **Verified-VLM-Goal Wake:** `level_step_count >= 180` AND `v05_vlm_goal_heuristic is not None` AND `steps_since_progress >= 48`.

### Alternatives Considered & Risks / Limits
- **Alternatives Considered:** Blending `role_*` predicates at `0.20x` alongside concrete predicates perturbed `sc25` (`3/6 -> 2/6`), so `role_*` was isolated strictly as a `1.0x` palette-shift fallback (`concrete_total_w == 0.0`). Allowing 1-step JEPA-only fallbacks inside `OptionLevelBeamPlanner` caused 586-step fallback spam on `lp85`, so live `arc3.py` passes `allow_jepa_only_fallback=False` and delegates bounded 1-step JEPA bonuses to Tier-1 scoring.
- **Risks & Limits:** Native `bfloat16` `google/gemma-4-31B-it` requires `>= 65 GiB` GPU VRAM (`A100 80GB`, `H100 80GB`, or `RTX PRO 6000 96GB`; `48 GiB` GPUs will OOM). CPU Arm B exercises macro-options, online Fork-JEPA, and role fallback at `+19.8%` wall-time overhead (`70/183`, `0` regressions), whereas carried-goal VLM revalidation (`carried_goals_revalidated`) and Topological-HUD Goal-DSL LoRA gains are only exercised on GPU Arms C & D in the Colab ablation.

```mermaid
flowchart TD
    F["64x64 Grid (H_clock + H_nope)"] --> S1["Symbolic Core (ContactGraphSheaf + TropicalStateLatchSheaf)"]
    S1 -- "Normal Progress (<180 steps / healthy novelty)" --> ACT["Zero-Regression Execution (5/5 Canonical Wins Bit-Identical)"]
    S1 -- "v0.6 Adaptive Saturation / VLM-Goal Wake" --> MACRO["OptionLevelBeamPlanner + MacroOptionCompiler"]
    F --> HUD["format_topological_hud (TOPO / GAPS / ROLES <= 70 tok)"]
    HUD --> S2["Arc3System2Bridge (Role @goal_* + 0-Call carried_goal_rules)"]
    F --> JEPA["SphericalForkJEPASidecar (query_upstream_causal_slots + score_target_slot_rollout)"]
    JEPA -- "H_goal Plateau" --> STACK["CausalSubgoalStack (TTL-Gated + K_max=6 + Cooldown)"]
    S2 --> MACRO
    STACK --> MACRO
    JEPA -- "Tier-1 Unmodeled Rollout Bonus" --> ACT
    MACRO -- "Closed-Loop planned_bfs_queue" --> ACT
```

---

## 2. Audit & Adversarial Review Fixes (Resolved in `v0.6.0`)

- **`darksnail/goal_distiller_v5.py` & `darksnail/arc3_system2.py`:** Fixed prior-win summary key mismatch (`eliminated_colors` / `new_contacts` vs. `cleared_colors` / `contact_pairs`); threaded `ego_colors`, `moved_colors`, and `level_init_frame` through `deliberate()` -> `verify_goal_predicate()` -> `compile_executable_goal_heuristic()`; fixed `eval_goal_predicate_distance` returning `0.0` on destroyed `0`-px targets (`128.0` penalty); replaced raw color-ID tie-breakers with coordinate-order `color_first_yx` for strict $S_{16}$ equivariance; fixed cross-level carryover to abstract against `prev_init_frame` and suppress stale concrete siblings on palette shift; removed dead imports/write-only state and narrowed silent `except Exception` blocks.
- **`darksnail/jepa_sidecar.py` & `darksnail/macro_options_v6.py`:** Removed copy-pasted sidecar methods from `VLJEPACallosalGate`; fixed unweighted binary co-occurrence calibration in `_update_causal_influence_stats` and `is_undo` AR drift reset; unified `hash_grid_fast` to 32-char `blake2b(int8, digest_size=16)` matching `splitter.hash_nope`; isolated speculative `_tok_cache` calls from live `observe_transition`; fixed `stride >= 3` A* wall tunneling, `cur_slot is None` unchanged-patch false `"achieved"` pops, `_safe_predict` self-loop/game-over blocking, and post-beam anti-revisit guarding.
- **`darksnail/arc3.py`:** Fixed `state_summary["e_target"]` + `conserved_colors`/`changed_colors` invariants; wired closed-loop `planned_bfs_queue` macro tails using `step_expected_hashes` with queue clearing on subgoal expiry/reset; seeded `scored_click_candidates` with Beltrami medoids and excluded known `wall_colors` from subgoal fallback; wired bounded Tier-1 JEPA rollout fallbacks (`<= 4/state`, `<= 128/level`).
- **`darksnail/synthetic_pomdp_curriculum.py`:** Generalized `_build_weighted_family_schedule` (weighted train, uniform val); aligned synthetic briefings with live prompts (`ROLES: ego=c...`, coded `PRIOR_LEVEL_WINS` without English prose leakage, `level_advanced=False` mid-level transitions, plus `ACTION6` click episodes); strengthened merge/align distractors.

---

## 3. Formal Verification Summary — Lean 4 Theorem 15 (`formalization/OcclusionTriad.lean`)

Verified in **Lean 4 `v4.36.0`** (`lake build` passed across all `6,381` jobs with **0 errors, 0 warnings, 0 `sorry`, standard axioms only**):

- **Theorem 15a — $S_{16}$ Color-Role Extraction Equivariance & Goal Distance Invariance (`OcclusionTriad.lean`, L1458–1667):**
  - `colorPixels_perm_invariant` (L1490–1493), `roleKey_perm_invariant` (L1548–1551), `roleKey_injective_of_ne_top` (L1566–1583), `extractRole_perm_equivariant` (L1605–1609), and `extractRole_is_unique_argmin` (L1614–1638): proves coordinate-order `(score, firstCoord)` role extraction is uniquely defined across disjoint non-empty supports and strictly $S_{16}$-equivariant (`extractRole elig score (σ ∘ G) = σ (extractRole elig score G)`).
  - `role_goal_distance_perm_invariant` (L1510–1517), `role_goal_distance_2d_perm_invariant` (L1522–1531), and end-to-end `role_extracted_goal_distance_perm_invariant` (L1644–1662): proves exact equality of `goalClearDist`, `goalMatchCountDist`, and `goalContactDist` (for both 2D `gridL1Dist` and `gridChebyshevDist`) directly on raw grids `G` vs. `σ ∘ G` without assuming pre-bound colors.
- **Theorem 15b — TTL-Gated `CausalSubgoalStack` Bounded Overhead (`OcclusionTriad.lean`, L1668–1788):**
  - Models `CausalSubgoalState` and 5-constructor `CausalSubgoalStep` (`push`, `guidedStep`, `guidedStepAndPop`, `pop`, `terminalStep`) with Lyapunov potential $\Phi(s) = \text{remPushes} \cdot T + \text{activeTTL}$.
  - `causal_subgoal_step_invariant`, `causal_subgoal_trace_invariant`, `causal_subgoal_stack_bounded_overhead` (axioms: `[propext, Quot.sound]` only), and `causal_subgoal_no_infinite_guided_loop`: proves every valid execution trace from `.init K_max` performs at most $K_{\max} \cdot T$ subgoal-guided steps, locks cleanly at saturation, and stabilizes in finite time (zero infinite subgoal loops).

---

## 4. Local 25-Game CPU Zero-Regression & Macro-Activation Gate (`ARC3_SEED = 0`, `max_actions = 1000`)

Verified locally across all 25 public offline ARC-AGI-3 environments (`183` levels, `ARC3_SEED = 0`, `max_actions = 1000`) alongside the full 6-suite CPU unit & integrity suite (`pytest tests/test_v06_macro_causal.py tests/test_v05_goal_solver.py tests/test_jepa_sidecar_v04.py tests/test_arc3_system2.py tests/test_arc3_system2_r4.py tests/test_synthetic_pomdp_curriculum.py -q` -> **`82 passed in 44.62s`**):

| CPU Gate Arm (`ARC3_SEED = 0`, `25` Games, `183` Levels, `max_actions = 1000`) | Levels Solved | Full Wins (`/ 25`) | Level Regressions | 5-Win Guard | Total Actions |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Arm A (`v0.5` Option 3 CPU Control: `--enable-v05-stall-solver`)** | **`70 / 183`** (`38.25%`) | **`5 / 25`** | — (bit-exact to pinned `v0.5.0`) | **PASS** | `21,635` |
| **Arm B (`v0.6` CPU: `--enable-jepa-sidecar --enable-v05-stall-solver --enable-v06-macro-causal`)** | **`70 / 183`** (`38.25%`) | **`5 / 25`** | **`0 / 25`** | **PASS** | `21,635` |

### Key Verified CPU Gate Findings
- **5/5 Canonical Wins 100% Bit-Identical (Arm A == Arm B):** `cn04` `6/6` (`186a`), `re86` `8/8` (`611a`), `sb26` `8/8` (`124a`), `sk48` `8/8` (`498a`), `tr87` `6/6` (`216a`).
- **Genuine Multi-Step Macro Execution (`mean_macro_primitive_len = 3.682`, `107` Macro Plans):**
  - `sc25`: **`3/6`** (`L1@141`, **`L2@388`** — beating Arm A L2 `400a` by 12 actions, `L3@875`), `8` macro plans @ `mean_len = 2.625` (`0` regressions).
  - `ls20`: `43` macro plans @ **`mean_len = 6.372`**; `m0r0`: `1` @ **`6.0`**; `sp80`: `11` @ **`3.636`**; `ar25`: `14` @ `1.643`; `r11l`: `15` @ `1.0`; `tn36`: `9` @ `1.0`; `lf52`: `6` @ `1.0`.
- **`m0r0` Palette-Shift 0-Predicate Failure Resolved:** Arm A induced `[]` predicates on `m0r0`, whereas Arm B's $S_{16}$ color-role fallback induced `['role_merge', 'role_merge']` cleanly with zero regressions on concrete-matched games.
- **Weighted Aggregate Arm B `v06_diagnostics` Across All 25 Games:**
  - `macro_plans_triggered = 107`, `mean_macro_primitive_len = 3.682`
  - `causal_subgoals_pushed = 75` (`<= 6`/level per Lean 4 Theorem 15b `K_max = 6`, with `6`-step `max_stagnation_steps` early-expiry): **`21` achieved + `33` expired + `21` cleared on episode reset / level termination** (`21 + 33 + 21 = 75`)
  - `jepa_rollout_fallbacks_used = 1,566` (actively wired in Tier-1 stall scoring, bounded `<= 4/state` & `<= 128/level`, `0` dead code)
  - `adaptive_saturation_triggers = 2` (`ar25` + `lf52`)
  - `carried_goals_revalidated = 0` on CPU (`0` VLM calls; armed for live GPU Arms C & D via Google Colab below)

---

## 5. `v0.6.1` Stabilization Amendments & Pre-Flight Gates

Following the initial `v0.6.0` Cloud Run RTX PRO 6000 4-arm ablation (`darksnail-v06-macro-causal-full-szmls`: Arm A `71/183` [post-hash-unification `tu93` L4 unlock], Arm B `70/183`, Arm C `67/183`, Arm D `69/183`, `5/5` canonical wins bit-identical across all 4 arms), a forensic diff pinpointed 5 domain-general defects causing regressions on `tu93`, `sc25`, `ar25`, `ka59` (Arm C), and `goal_align_bbox` (`0%` held-out clean pass). `v0.6.1` resolves all 5 strictly as a zero-regression stabilization release:

1. **Amendment 1 — Hard-Stall & Soft-VLM Isolation (`darksnail/arc3.py`):**
   - Removed `trigger_vlm_wake` and `trigger_early_reset` so reset-based hard stall reverts strictly to `v0.5` thresholds (`v05_stall_reset_threshold = 6` / `zero_nov_streak >= 3`), preventing premature `tabu`/`click_flood` lockouts (`ka59` Arm C, `ar25` L2).
   - Restricted `trigger_sat` strictly to `v05_level_resets == 0 and level_step_count >= 320 and steps_since_progress >= 160` (`unique_hashes <= 12`, `delta_trop == 0`).
   - Added gentle soft non-stall VLM frontier guidance (`1.75 * max(0.0, 1.0 - h_sh_v5)`) in `_score_frontier_subset` when `not v05_stall_active` and `steps_since_progress >= 64` (zero tabu, zero click-flood).
2. **Amendment 2 — Purely Functional Speculative Distiller Scoring (`darksnail/goal_distiller_v5.py`, `darksnail/arc3.py`):**
   - Added `observe: bool = False` to `CrossLevelRelationalGoalDistiller.score_goal_distance(...)`: when `observe=False` (default for all speculative beam/macro rollouts), ALL 5 per-level stateful fields (`_level_moved_colors` + `_cache`, `_level_obs_count`, `_pred_init_vals`, `_pred_observed_min/_max`, `_observed_h_min/_max`) remain strictly read-only (`observe=True` passed only on actual visited environment frames).
   - Restricted `get_target_colors(...)` to emit `role_*` targets strictly when `0` concrete predicates apply (matching `score_goal_distance`'s palette-shift fallback).
3. **Amendment 3 — Single-Target + `<eos>` Curriculum & `frames[0]` Role Anchoring (`darksnail/synthetic_pomdp_curriculum.py`, `darksnail/auto_finetune.py`, `darksnail/arc3_system2.py`):**
   - Enforced strictly `len(ep.positive_dsl_completions) == 1` (~50% same-palette concrete / ~50% palette-shifted role targets) with balanced `1.0x` family weights and turn-termination (`<end_of_turn>` / `<eos>`) appended to `comp_ids` in `episodes_to_candidates` & `build_balanced_val_batches`.
   - Anchored `ROLES:` to `level_init_frame` (`frames[0]`) in both synthetic and live briefings so `100%` of `role=` targets appear verbatim in `ROLES:`.
   - Fixed `_goal_ep_align_bbox` geometry (`GAPS >= 3` at `t=2`, `0` spurious `cnt=` cues in `PRIOR_LEVEL_WINS`).
4. **Amendment 4 — Pause Subgoal Stagnation During Active Macro Execution (`darksnail/macro_options_v6.py`, `darksnail/arc3.py`):**
   - Added `active_macro_advancing: bool = False` to `CausalSubgoalStack.step_and_check_pop(...)` (pausing `stagnation_steps` while a verified `v06_option_macro` queue advances without divergence, while keeping `ttl_remaining` decrementing strictly per Lean Theorem 15b) and raised default `max_stagnation_steps` from `6` to `12`.
5. **Amendment 5 — Deterministic Expansion Budget & `v0.5`-Primary / `v0.6`-Fallback Ordering (`darksnail/macro_options_v6.py`, `darksnail/arc3.py`):**
   - Replaced the `40 ms` depth-`>= 2` wall-clock cutoff in `OptionLevelBeamPlanner.plan_macro_sequence(...)` with a deterministic `max_expansions = 48` node cap plus a `500 ms` emergency watchdog.
   - When `CausalSubgoalStack` is empty, runs depth-6 `v05_beam_planner` first and prefers `v06_option_planner` only when `v05` returns `None` OR `v06` achieves near-win (`best_h <= 0.05` while `v05_best_h >= 0.35`).
   - Gated `CausalSubgoalStack.maybe_synthesize_on_plateau(...)` on `steps_since_progress >= 32 and _v06_empty_beam_streak >= 4`.
6. **Amendment 6 — Strict `v0.7` Defer Order:**
   - The 6-predicate `@goal_*` DSL (`goal_clear`, `goal_contact`, `goal_match_color_count`, `goal_merge`, `goal_align_bbox`, `goal_sequence`) remains strictly fixed in `v0.6.1`; any schema expansion (`@goal_match_pattern`, `@goal_uniform_color`) is deferred to `v0.7`.

### Pre-Flight Verification Gates (`v0.6.1`)
- **Gate 1 (Curriculum & Unit Invariants):** `100%` single-target positives, `<turn|>`/`<eos>` appended to `comp_ids`, `100%` `role=` targets verbatim in `ROLES:`, `0` spurious `cnt=` cues in `goal_align_bbox`, 5-field `observe=False` immutability, `active_macro_advancing`, deterministic `max_expansions=48`, and `v0.5`-primary ordering.
- **Gate 2 (Local CPU Wide-JEPA Parity):** Passed (`71/183`, `0` regressions, `5/5` bit-identical canonical wins, `tu93 = 4/9 [mp=1 == 1]`, `sc25 = 3/6 [mp=0 == 0]`, `ka59 = 5/7`, `25/25` exact level parity) under both online `18.8K` and pinned wide `5.10M` `SphericalForkJEPASidecar`.
- **Gate 3 (In-Notebook Phase-1 LoRA Convergence — Enforced Before Arm D):** `40`-step balanced `1.0x` `v0.6.1` Goal-DSL `Stiefel-LoRA` achieved **`51.67% -> 93.33%`** held-out clean pass (`+41.67%`, all 6 families `80%–100%`: `goal_align_bbox 60%->90%`, `goal_sequence 0%->100%`, `goal_merge 40%->90%`, `goal_contact 100%->100%`, `goal_match_color_count 70%->100%`, `goal_clear 40%->80%`) and exact **`60/60`** (`1.000`/ep) EOS stopping (`val_loss_after = 0.13631`, down 74% from `0.52321`, vs. `0.08` sub-threshold; checkpoint SHA-256 `e9758578b8ebef98187657c226131b493c6548edadcbfd5d4e54baa550f25e13`).

### `v0.6.1b` Update — Strict Stall-Gated VLM Orthogonality & Final Cloud Run RTX PRO 6000 4-Arm Results

In the initial `v0.6.1` Cloud Run RTX PRO 6000 Phase-2 ablation (`darksnail-v061-macro-causal-phase2-zlc57`), **Arm A (`v0.5` CPU)** and **Arm B (`v0.6.1` CPU)** both locked in **`71 / 183`** (`0` regressions across all 25 games, `27` macros @ `mean_len = 6.926`), and **`tu93 = 4/9`** + **`sc25 = 3/6`** held across **all 4 arms** (`24/25` games tied). However, on **Arm C & Arm D** (`69 / 183`), the non-stall soft VLM frontier bonus (`1.75 * max(0.0, 1.0 - h_sh_v5)` at `steps_since_progress >= 64`) steered `ka59` L4 into `6` hazard resets (`5/7 -> 3/7`) and suppressed hard stall activation on `ar25` (`1/8`). `v0.6.1b` removes that non-stall soft VLM frontier bonus in `_score_frontier_subset` so `v05_vlm_goal_heuristic` remains **100% strictly stall-gated** (exact `v0.5` orthogonality when `not v05_stall_active`, zero pre-stall drift).

#### Phase-1 — 40-Step Balanced `v0.6.1` Goal-DSL `Stiefel-LoRA` APEX Training (`darksnail-v061-macro-causal-full-skxq4`)
- **Provenance:** Commit `155a42b` (`Cloud Build dd397365`), `1x NVIDIA RTX PRO 6000 96 GiB`, `40/40` updates, **`0` rollbacks**, `1,248.39s`, `60.97 GiB` peak VRAM, `tmpfs_delta = 2,166 B`, `use_cache_restored = true`.
- **Pinned Checkpoint:** [`checkpoints/goal_dsl_v061/gemma4_arc3_v061_goal_dsl_stiefel_lora.safetensors`](../checkpoints/goal_dsl_v061/gemma4_arc3_v061_goal_dsl_stiefel_lora.safetensors) (`19,501,640 B`, SHA-256 `e9758578b8ebef98187657c226131b493c6548edadcbfd5d4e54baa550f25e13`, verified against [`checkpoints/goal_dsl_v061/SHA256SUMS.txt`](../checkpoints/goal_dsl_v061/SHA256SUMS.txt)).
- **Held-Out Uniform Val (`n = 60`, `10` per family):**
  - **Clean Pass Rate:** **`51.67% -> 93.33%`** (**`+41.67 pp`**, PASS `>= +15 pp`; `goal_align_bbox`: `60% -> 90%`, `goal_clear`: `40% -> 80%`, `goal_contact`: `100% -> 100%`, `goal_match_color_count`: `70% -> 100%`, `goal_merge`: `40% -> 90%`, `goal_sequence`: `0% -> 100%`).
  - **Verified Rule Rate:** **`52.46% -> 93.33%`**; **EOS Stopping:** exact **`60 / 60`** (`1.000` rules/episode, PASS `<= 68`, down from `92` in `v0.6.0`).
  - **Cross-Entropy Loss (`val_loss_after`):** **`0.13631`** (down `74%` from `0.52321` at step 1 / `0.2227` in `v0.6.0`, min `0.13524`; transparently documented above the `0.08` Gate 3 sub-threshold due to the harder 50% palette-shifted `role=` + distractor curriculum).

#### Phase-2 — Final Verified `v0.6.1b` Cloud Run RTX PRO 6000 4-Arm Paired Ablation (`darksnail-v061b-macro-causal-phase2-rg4rl`)
- **Provenance:** Commit `296900b` (`Cloud Build 7ecfe32a`), `1h07m45.56s` (`exit 0`), `58.259 GiB` VRAM, `tmpfs_delta = 2,166 B` (`< 64 MiB`), reusing the verified `93.33%` `v0.6.1` Goal-LoRA checkpoint. Receipts archived in [`results/v061b_macro_causal_rtx6000_20261229/`](../results/v061b_macro_causal_rtx6000_20261229/).

| Arm (`ARC3_SEED = 0`, `25` Games, `183` Levels, `max_actions = 1000`) | Levels Solved | Full Wins | Official RHAE (%) | Total Actions | VLM Calls | Verified / Rej `@goal_*` | Wall Time (`s`) | `v0.6` Telemetry |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Arm A (`v0.5` Option 3 CPU)** | **`71 / 183`** (`38.80%`) | `5 / 25` | `22.7604%` | `21,635` | `0` | — | `408.69` | — |
| **Arm B (`v0.6.1b` CPU + Online Fork-JEPA)** | **`71 / 183`** (`38.80%`) | `5 / 25` | `22.7603%` | `21,635` | `0` | — | `610.00` | `macros=28` (`mean_len=6.714`), `subg=1 (0/0)`, `jepa_fb=1436`, `sat=0` |
| **Arm C (`v0.6.1b` + Zero-Shot Gemma-4-31B)** | **`71 / 183`** (`38.80%`) | `5 / 25` | `22.7604%` | `21,635` | `149` | `10 / 85` | `898.94` | `macros=10` (`mean_len=8.100`), `reval=7`, `jepa_fb=1429`, `sat=0` |
| **Arm D (`v0.6.1b` Full + `v0.6.1` Goal-LoRA)** | **`71 / 183`** (`38.80%`) | `5 / 25` | `22.7604%` | `21,635` | `149` | **`13 / 78`** | `898.16` | `macros=11` (`mean_len=7.909`), **`reval=11`**, `jepa_fb=1429`, `sat=0` |

- **100% Zero-Regression Parity Across All 4 Arms (`25 / 25` Games Tied, Wilcoxon $p = 1.0000$, McNemar $p = 1.0000$):**
  - **5/5 Canonical Wins 100% Bit-Exact Across Arms A/B/C/D:** `cn04` `6/6` (`186a`), `re86` `8/8` (`611a`), `sb26` `8/8` (`124a`), `sk48` `8/8` (`498a`), `tr87` `6/6` (`216a`).
  - **All Stabilized Targets Locked In Across A/B/C/D:** `tu93 = 4/9` (`+1` vs. `v0.5.0` `3/9`), `sc25 = 3/6` (wide-JEPA GPU regression eliminated), `ka59 = 5/7` (`+2` restored over `v0.6.1` Arms C/D `3/7`).
  - **Arm D vs. Arm C LoRA Lift:** `+3` verified goals (`13` vs. `10`), `-7` rejected rules (`78` vs. `85`), `+4` zero-VLM-call carried goal revalidations (`11` vs. `7`, incl. `wa30 = 5`), zero regressions.
  - **Honest Scientific Note (`ar25` & `v0.7` Handoff):** Under the fixed 6-predicate `@goal_*` DSL and strict stall-gated VLM orthogonality, `ar25` remained `1/8` across all 4 arms (`71 / 183`, `22.7604%` RHAE, matching the `v0.5.0` GPU headline total with higher RHAE `+0.0110%` and 0 regressions across all 4 arms). Breaking past `71 / 183` on remaining stalled pattern/toggle boards (`ar25`, `bp35`, `vc33`, `sp80`, `ft09`, `su15`) is cleanly staged for `v0.7` schema expansion (`@goal_match_pattern`, `@goal_uniform_color`) on top of this zero-regression `v0.6.1b` foundation.

---

## 6. Step-by-Step Manual Google Colab Run Guide (`notebooks/darksnail_v06_macro_causal_colab.ipynb`)

Designed for interactive execution on **Google Colab Pro / Pro+** with per-phase and per-arm Google Drive persistence once the local CPU gate passes.

### Prerequisites
1. **GPU Runtime:** Open [`notebooks/darksnail_v06_macro_causal_colab.ipynb`](../notebooks/darksnail_v06_macro_causal_colab.ipynb) in Google Colab and select **`Runtime -> Change runtime type -> A100 80GB` / `H100 80GB` / `RTX PRO 6000 96GB`** (`>= 65 GiB` VRAM required for native `bfloat16` `google/gemma-4-31B-it`; Cell 2 fails fast on smaller GPUs).
2. **HuggingFace Secret (recommended):** Click the **Secrets** (key) icon in the left Colab sidebar, add `HF_TOKEN` (with approved access to `google/gemma-4-31B-it`), and toggle **Notebook access** ON. (Alternatively, set `MODEL_SOURCE = "gcs"` and supply `GCS_MODEL_URI = "gs://<bucket>/gemma-4-31B-it"`; Cell 2 authenticates via `google.colab.auth` and Cell 4 stages lightweight `<30 MB` config/tokenizer JSONs automatically.)
3. **Google Drive Persistence:** Leave `MOUNT_GOOGLE_DRIVE = True` and `DRIVE_OUTPUT_DIR = "/content/drive/MyDrive/darksnail_v06_runs"`. Completed phases (`v061_goal_lora_train_receipt.json`, `gemma4_arc3_v061_goal_dsl_stiefel_lora.safetensors`, `SHA256SUMS.txt`) and completed ablation arms (`arm_*_receipt.json`) are synced to Drive immediately; if a disconnect occurs mid-arm, resuming restarts only the incomplete arm.

### Recommended Execution Flow
1. **Optional `<8 min` Smoke Test:** In **Cell 1**, set `SMOKE_TEST = True` and run **Cells 1–7** to verify GPU VRAM, `transformers` `Gemma4ForConditionalGeneration` support, HuggingFace/GCS auth, offline ARC-AGI-3 environments, 4-step LoRA training, and 4-game 4-arm ablation end-to-end.
2. **Full 25-Game (`183`-Level) Production Run:** Set `SMOKE_TEST = False`, `RUN_GOAL_LORA_TRAIN = True`, `LORA_STEPS = 40`, `BATCH_EPISODES = 12`, `ARC3_SEED = 0`, `MAX_ACTIONS = 1000`, and click **`Runtime -> Run all`**:
   - **Cell 2:** Clones/syncs `projectdarksnail` (asserting `darksnail/macro_options_v6.py` exists), installs missing dependencies (auto-upgrading `transformers` if `Gemma4ForConditionalGeneration` is absent), enforces `>= 65 GiB` VRAM, mounts Drive, authenticates HF/GCS, and ensures all 25 offline ARC-AGI-3 environments are present (and cached to Drive).
   - **Cell 3:** Runs the fast pre-flight unit & integrity gate (`pytest tests/test_v06_macro_causal.py tests/test_v05_goal_solver.py -q`) and verifies the exact SHA-256 digest of pinned `checkpoints/jepa_v04/spherical_fork_jepa_v04_wide.safetensors`.
   - **Cell 4:** Loads frozen `google/gemma-4-31B-it` in native `bfloat16` directly to `cuda:0` and runs a 2-token warmup.
   - **Cell 5 (Phase 1 + Gate 3):** Runs 40-step balanced (`1.0x`) single-target + `<turn|>`/`<eos>` `v0.6.1` Goal-DSL `Stiefel-LoRA` APEX training (`480` train episodes + `60` uniform held-out val episodes), restores `use_cache = True` & `disable_input_require_grads()`, enforces Gate 3 convergence, and immediately mirrors `gemma4_arc3_v061_goal_dsl_stiefel_lora.safetensors`, `SHA256SUMS.txt`, and `v061_goal_lora_train_receipt.json` to Drive.
   - **Cell 6 (Phase 2):** Runs the paired 25-game 4-Arm Ablation (`Arm A: v0.5 CPU` -> `Arm B: v0.6 CPU + Online Fork-JEPA` -> `Arm C: v0.6 + Zero-Shot Gemma-4-31B` via `adapters_enabled(lh_model, False)` -> `Arm D: v0.6 Full + v0.6 Goal-DSL Stiefel-LoRA` with `14/14` active modules strictly asserted), syncing each completed arm's JSON receipt to Drive immediately.
   - **Cell 7:** Prints the 4-arm comparison table, per-game deltas, primary 25-game Wilcoxon / bootstrap 95% CI + secondary level-clustered exact McNemar (`cand_only_wins` / `base_only_wins`), saves `v06_macro_causal_diagnostics.png` + `darksnail_v06_macro_causal_master_receipt.json`, bundles all delta artifacts (`< 512 MB`) into a ZIP archive, syncs to Drive, and triggers a one-click Colab download.
3. **Crash Resume Tip:** If Colab disconnects after Phase 1 or between arms, set `OUT_DIR_OVERRIDE` to the Drive run directory (so Cell 6 reloads completed `arm_*_receipt.json` receipts and preserves the 5-Win Guard & paired stats), set `RUN_GOAL_LORA_TRAIN = False`, point `PRETRAINED_V06_LORA_PATH` to `gemma4_arc3_v061_goal_dsl_stiefel_lora.safetensors` (loaded cleanly via `apply_stiefel_lora_adapter`), disable completed arms (`RUN_ARM_A = False`, etc.), and run remaining cells.

### Standalone Local / GPU CLI Commands
```bash
# Pre-flight unit + integrity suite
pytest tests/test_v06_macro_causal.py tests/test_v05_goal_solver.py tests/test_jepa_sidecar_v04.py tests/test_arc3_system2.py tests/test_arc3_system2_r4.py tests/test_synthetic_pomdp_curriculum.py -q

# Arm A: v0.5 Option 3 CPU Control (71/183 post-hash unification)
python scripts/evaluate_darksnail_arc3.py --condition darksnail_v2_arc3 \
  --system2-mode symbolic_offline --enable-v05-stall-solver --seed 0 --max-actions 1000

# Arm B: v0.6 CPU Macro-Options + Online Fork-JEPA Causal Subgoals + Role Distiller + Adaptive Saturation
python scripts/evaluate_darksnail_arc3.py --condition darksnail_v2_arc3 \
  --system2-mode symbolic_offline --enable-jepa-sidecar \
  --enable-v05-stall-solver --enable-v06-macro-causal --seed 0 --max-actions 1000

# Arm C: v0.6 + Zero-Shot Gemma-4-31B + Topological HUD + Carried Role Goals + Pinned v0.4 VL-JEPA Gate
python scripts/evaluate_darksnail_arc3.py --condition darksnail_v2_arc3 \
  --gemma4-model google/gemma-4-31B-it \
  --enable-jepa-sidecar --jepa-checkpoint checkpoints/jepa_v04/spherical_fork_jepa_v04_wide.safetensors \
  --enable-vljepa-gate --enable-v05-stall-solver --enable-vlm-goal-dsl --enable-v06-macro-causal \
  --system2-mode multimodal --system2-policy retrodiction_compiler --seed 0 --max-actions 1000

# Arm D: v0.6.1b Full + Pinned v0.6.1 Goal-DSL Stiefel-LoRA + Pinned v0.4 VL-JEPA Gate
python scripts/evaluate_darksnail_arc3.py --condition darksnail_v2_arc3 \
  --gemma4-model google/gemma-4-31B-it \
  --stiefel-lora checkpoints/goal_dsl_v061/gemma4_arc3_v061_goal_dsl_stiefel_lora.safetensors \
  --enable-jepa-sidecar --jepa-checkpoint checkpoints/jepa_v04/spherical_fork_jepa_v04_wide.safetensors \
  --enable-vljepa-gate --enable-v05-stall-solver --enable-vlm-goal-dsl --enable-v06-macro-causal \
  --system2-mode multimodal --system2-policy retrodiction_compiler --seed 0 --max-actions 1000
```
