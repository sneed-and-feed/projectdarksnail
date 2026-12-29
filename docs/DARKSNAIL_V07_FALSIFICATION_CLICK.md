# Project DarkSnail `v0.7.0` — Empirical Sufficiency Falsification, Component-Relational Click Laws & 8-Schema Goal-DSL `Stiefel-LoRA`

**Target Backbone:** Frozen **`google/gemma-4-31B-it`** (`bfloat16`, $L = 60$ `5:1` Local/Global layers, $d = 5376$, 25% `p-RoPE`) + pinned `v0.4.0` `SphericalForkJEPASidecar` / `VLJEPACallosalGate` (`19.84 MiB`) + balanced 52-step 8-family `v0.7.0` Goal-DSL `Stiefel-LoRA` (`14/14` global modules `L23..L59`).

**Primary Modules (`v0.7.0`):**
- [`darksnail/click_laws_v7.py`](../darksnail/click_laws_v7.py) (`ComponentClickLaw`, `ComponentClickDreamer` — 100% exact pixel retrodiction across `component_recolor`, `stencil_toggle`, and `selector_paint`)
- [`darksnail/goal_distiller_v5.py`](../darksnail/goal_distiller_v5.py) (Pillar 1 latch-scoped `record_mirage_state`, `falsified_mirage_states`, strict `observe=False` immutability, plus symbolic `subpanel_d4_match` and `region_uniformity`)
- [`darksnail/arc3_system2.py`](../darksnail/arc3_system2.py) (8-schema `GOAL_DSL_KINDS` adding `@goal_match_pattern` and `@goal_uniform_color`, `FALSIFIED:` HUD line, and latch-scoped VLM heuristic demotion)
- [`darksnail/synthetic_pomdp_curriculum.py`](../darksnail/synthetic_pomdp_curriculum.py) (8-family anti-dilution synthetic curriculum: `640` balanced train / `80` uniform held-out val, 1 deterministic positive/ep, `<turn|>`/`<eos>` stopping, `frames[0]`-anchored `ROLES:`, explicit cross-family hard negatives)
- [`darksnail/macro_options_v6.py`](../darksnail/macro_options_v6.py), [`darksnail/arc3.py`](../darksnail/arc3.py), & [`scripts/evaluate_darksnail_arc3.py`](../scripts/evaluate_darksnail_arc3.py) (`--enable-v07-falsification-click`, unstarved `CausalSubgoalStack`, novelty-saturated Flat-H trigger with Reset-Safety Valve, 1-shot pure-click VLM wake, `v07_diagnostics`)
- [`formalization/OcclusionTriad.lean`](../formalization/OcclusionTriad.lean) (Lean 4 `v4.36.0` Theorem 16a & Theorem 16b: `mirage_falsification_bounded_detours` and `mirage_falsification_eventual_valid_goal`)
- [`scripts/gcp_gpu_runner/`](../scripts/gcp_gpu_runner/) (`--params-json`, declarative Cloud Build & two-phase Cloud Run RTX PRO 6000 YAML templates)
- [`notebooks/darksnail_v07_falsification_click_colab.ipynb`](../notebooks/darksnail_v07_falsification_click_colab.ipynb) & [`tests/test_v07_falsification_click.py`](../tests/test_v07_falsification_click.py)

**Strict Integrity (`ARC3_INTEGRITY_MANIFEST`):** Zero game-ID branching, zero environment-source inspection, zero wall-clock cutoffs in `v0.7.0` logic, bit-exact `v0.6.1b` parity when `--enable-v07-falsification-click` is off, and apples-to-apples `ARC3_SEED = 0`, `max_actions = 1000` evaluation across all 25 public ARC-AGI-3 games (`183` levels).

---

## 1. Motivation: Breaking Past the `71 / 183` Plateau Without Regressions

The `v0.6.1b` Cloud Run RTX PRO 6000 4-arm ablation locked in exact **`71 / 183`** (`22.7604%` RHAE, `5/5` canonical wins bit-identical, `0` regressions across Arms A–D). Forensic telemetry exposed four structural bottlenecks preventing further gains:

1. **Unfalsified Level-1 Goal Mirages & Starved `CausalSubgoalStack`:** When an L1-induced predicate reached zero distance on a non-winning L2+ state (`H <= 0.02`, `level_advanced == False`), the solver repeatedly planned back into the same non-winning terminal state while `_v06_empty_beam_streak` sat behind the 64-state `_v05_beam_attempted_states` cache guard (`0` subgoals pushed on stalled boards).
2. **Coordinate-Bound `ACTION6` Click Planning:** Beam search could only simulate previously observed `(6, x, y)` coordinates, leaving unclicked components invisible to planning on pure-click and mixed toggle/paint boards.
3. **6-Schema Expressivity Ceiling:** `0 / 22` verified 6-schema VLM rules could express dihedral pattern matching across subpanels or board-wide foreground color uniformity without conflating shape correspondence with raw pixel counts.
4. **Stall-Trigger Dead Zones vs. Hazard Protection:** Trickle rules kept open-playfield stalls asleep, while pure-click boards received `0` VLM calls; conversely, naive pre-stall VLM boosts risked steering long zero-reset levels into hazard resets.

```mermaid
flowchart TD
    F["Real Frame F_t (H_nope + FSA latch_sig)"] --> EV["8-Schema Goal Evaluation (Distiller + VLM)"]
    EV -->|"H <= 0.02 & exact sat & not level_advanced"| FAL["Pillar 1: Empirical Sufficiency Falsification"]
    FAL -->|"Demote (p, latch_sig) 0.25x & Ban Mirage Hash"| SUB["Unstarved CausalSubgoalStack (Outside 64-State Guard)"]
    FAL -->|"Inject FALSIFIED: line (<= 24 tok)"| VLM["Gemma-4-31B 8-Schema Goal-LoRA"]
    F -->|"ACTION6 Transitions"| CLK["Pillar 2: ComponentClickDreamer (100% Pixel Retrodiction)"]
    CLK -->|"Predict Top-12 Unclicked Beltrami Medoids"| PLAN["v05_beam_planner -> v06_option_planner Fallback"]
    SUB -->|"Clear Beam Cache + Priority Slot/BBox"| PLAN
    VLM -->|"8 Schemas (+match_pattern, +uniform_color)"| PLAN
    F -->|"Novelty-Saturated Flat-H + Reset-Safety Valve"| WAKE["Pillar 2: Safe Flat-H & 1-Shot Pure-Click VLM Wake"]
    WAKE --> PLAN
    WAKE --> VLM
```

---

## 2. Four Architectural Pillars of DarkSnail `v0.7.0`

### Pillar 1 — Empirical Sufficiency Falsification & Unstarved `CausalSubgoalStack`
- **Latch-Scoped Mirage Strikes (`CrossLevelRelationalGoalDistiller.record_mirage_state`):** Keyed by `(pred_idx, str(latch_id))` matching `Arc3WorldModel.last_latch_signature`. Triggered exclusively on real non-winning transitions (`observe=True` path under `--enable-v07-falsification-click`) when a predicate attains strict exact satisfaction (`val <= 0.02` and raw exact criterion met).
- **Soft Latch Demotion & Instant Restoration:** Falsified `(pred_idx, latch_sig)` pairs are down-weighted by $0.25$ while at least one un-falsified predicate remains in `latch_sig`, and automatically recover full weight $1.0$ upon transitioning to a new FSA latch state. VLM goal heuristics expose the identical latch-scoped demotion contract (`mark_vlm_goal_falsified`, `effective_weight_for_latch`).
- **Mirage Terminal Rejection:** Both `StallGuidedBeamPlanner` and `OptionLevelBeamPlanner` forbid terminating a planned sequence on any hash in `falsified_mirage_states`, while still allowing plans to pass *through* a mirage state en route to a non-mirage state.
- **Strict `observe=False` Immutability:** Speculative rollouts never mutate `_falsified_pred_latches`, `_predicate_mirage_strikes`, `falsified_mirage_states`, `_cache`, or any calibration field.
- **Unstarved `CausalSubgoalStack` & `FALSIFIED:` HUD:** On a mirage strike, `_v05_beam_attempted_states` is cleared and `CausalSubgoalStack.maybe_synthesize_on_plateau(..., mirage_triggered=True)` runs outside the 64-state beam cache guard, prioritizing upstream causal switches outside `falsified_target_colors`. Active falsified VLM rules are injected into the System-2 briefing via a compact `FALSIFIED:` line (`<= 24` tokens, within the `395`-token briefing budget).

### Pillar 2 — `ComponentClickDreamer` & Safe Open-Playfield / Pure-Click Wakes
- **Translation-Equivariant Click Law Induction (`darksnail/click_laws_v7.py`):** Maintains a bounded 256-transition ring buffer of real `ACTION6(x, y)` transitions and induces deterministic rules across three strictly domain-general families:
  1. **`component_recolor`:** Clicking a 4-connected foreground component of color $c_1$ recolors its exact mask to color $c'$, composing cyclic rings.
  2. **`stencil_toggle`:** Clicking `(y, x)` toggles a fixed relative offset stencil (pixel stride or inferred tile stride) under a deterministic color cycle.
  3. **`selector_paint`:** Clicking a static HUD/palette swatch arms `active_paint_color`, predicting that clicking a mutable playfield component recolors it to the selected swatch color.
- **100% Exact Pixel Retrodiction Invariant:** Every candidate law is re-simulated over all observed clicks in the level/game; any single-pixel mismatch immediately prunes the candidate. Verified laws (`verified_transitions >= 2`) predict up to 12 unclicked Beltrami medoids inside beam search with zero wall-clock cutoffs.
- **Novelty-Saturated Flat-H Stall Trigger & Reset-Safety Valve:** Wakes open-playfield plateaus when `level_step_count >= 280`, `steps_since_best_h >= 120`, and rolling 64-step unique-state novelty drops to `<= 12` (or `>= 420` / `>= 180` / `<= 24`), while automatically disarming Flat-H VLM frontier steering if resets jump by `>= 2` without `best_h` improving.
- **1-Shot Pure-Click Stall VLM Wake:** When `is_pure_click and v05_stall_active and level_vlm_calls == 0`, grants at most one forced System-2 deliberation per level inside existing VLM caps.

### Pillar 3 — 8-Schema Executable Goal-DSL & Anti-Dilution Curriculum
`GOAL_DSL_KINDS` and `GOAL_MECHANIC_FAMILIES` expand cleanly from 6 to 8 domain-general predicates:

| Schema (`@goal_*`) | Parameters (Concrete / $S_{16}$ Role) | Symbolic CPU Mirror (`enable_v07_predicates=True`) | Explicit Hard-Negative Guard |
| :--- | :--- | :--- | :--- |
| `@goal_match_pattern` | `(color_a, color_b)` / `S16` Role `(role_a, role_b)` | `subpanel_d4_match` (all 8 $D_4$ dihedral transforms) | Equal pixel count with wrong shape rejects `@goal_match_color_count` |
| `@goal_uniform_color` | `(color)` / `(role)` | `region_uniformity` (excludes bg & static walls) | Preserves static walls; rejects `@goal_clear` and wall-color targets |

For `@goal_match_pattern`, given tight cropped masks $M_a, M_b$ padded to common bounding shape, the executable distance minimizes mismatch across all 8 dihedral symmetries $g$ in the dihedral group of order 8:

```math
d_{\mathrm{pat}}(M_a, M_b) = \min_{g \in D_4} \left(1 - \frac{\lvert M_a \cap g(M_b) \rvert}{\max(1, \lvert M_a \cup g(M_b) \rvert)}\right) \cdot \max(1, \lvert M_a \cup g(M_b) \rvert)
```

which equals $0$ if and only if the two cropped masks match up to a dihedral symmetry in $D_4$ (returning $64.0$ if either mask is empty).

The synthetic curriculum scales to **`640` balanced train (`8 x 80`)** and **`80` uniform held-out val (`8 x 10`)** episodes while preserving every `v0.6.1` Gate-1 invariant: strictly `1` deterministic positive completion per episode (`~50%` concrete / `~50%` role), `<turn|>`/`<eos>` turn-termination appended to completion token IDs, `frames[0]`-anchored `ROLES:`, and balanced `1.0x` family weights for `52`-step `Stiefel-LoRA` APEX training.

### Pillar 4 — Formal Verification: Lean 4 Theorem 16 (`formalization/OcclusionTriad.lean`)
In **Lean 4 `v4.36.0`** (`0` errors, `0` warnings, `0` `sorry`, standard axioms only), let $P$ be a finite predicate pool partitioned into sufficient goals and mirages $(P_\ast \subseteq P,\, M = P \setminus P_\ast)$, and let $Q$ be the finite FSA latch-state space. Under the latch-scoped falsification transition system `MirageFalsificationStep`:

```math
\text{detours}(s) = \lvert s.\text{falsified} \rvert \le \lvert P \setminus P_\ast \rvert \cdot \lvert Q \rvert
```

1. **Theorem 16a (`mirage_falsification_bounded_detours`):** Along any finite execution trace from `.init`, every falsified pair belongs to $(P \setminus P_\ast) \times Q$, the detour count equals the number of falsified pairs, and total terminal mirage detours are strictly bounded by $\lvert M \rvert \cdot \lvert Q \rvert$ (at most 1 detour per mirage predicate per latch).
2. **Theorem 16b (`mirage_falsification_eventual_valid_goal`):** Along any infinite trace from `.init`, there exists a finite step $N$ after which no further mirage detours occur (`detours` and `falsified` stabilize), and whenever $P_\ast$ is non-empty every sufficient goal remains strictly un-falsified across all latch states $q \in Q$.

---

## 3. Hardened Cloud Run RTX PRO 6000 Two-Phase Workflow

DarkSnail `v0.7.0` institutionalizes declarative Cloud Build and Cloud Run Job YAML templates under [`scripts/gcp_gpu_runner/`](../scripts/gcp_gpu_runner/) using strict placeholders (`<PROJECT_ID>`, `<PROJECT_NUMBER>`, `<REGION>`, `<BUCKET>`, `<PHASE1_RUN>`):

- **`run_headless_notebook.py --params-json`:** Accepts a single JSON object string merged with optional `--param KEY=VALUE` flags, eliminating `gcloud run jobs create --args` duplicate `--param` errors.
- **`cloudbuild.template.yaml` + `gcloudignore.template`:** 2-step cached Docker build (`E2_HIGHCPU_8`, `CLOUD_LOGGING_ONLY`, `docker pull ... || exit 0` + `--cache-from`) with a ~62 MiB context upload preserving `checkpoints/jepa_v04/`.
- **`job_v07_phase1.template.yaml` (Phase 1 — LoRA Training + Gate 3):** `1x nvidia-rtx-pro-6000`, `20` vCPU, `80Gi` RAM, `maxRetries: 0`, `timeoutSeconds: '10800'`, RO GCS FUSE `/mnt/models`, `RUN_GOAL_LORA_TRAIN=true`, `RUN_EVAL_ARMS=false`, `ALLOW_GATE3_OVERRIDE=0`, enforcing:
  - `tmpfs_delta < 64 MiB` during direct-to-VRAM streaming,
  - `val_after.episode_clean_pass_rate >= 0.88` on 80 uniform val episodes (`10`/family),
  - `per_family_min_clean_pass >= 0.80` across all 8 families,
  - `total_parsed_rules <= 84` (`<= 1.05` rules/ep),
  - `val_loss_after <= 0.15`, and `0` rollbacks.
- **`job_v07_phase2.template.yaml` (Phase 2 — 4-Arm Paired Evaluation):** Reuses `/mnt/models/darksnail-runs/<PHASE1_RUN>/gemma4_arc3_v07_goal_dsl_stiefel_lora.safetensors` (`RUN_GOAL_LORA_TRAIN=false`, `RUN_EVAL_ARMS=true`, `ALLOW_GATE3_OVERRIDE=0`, enforcing Phase-1 `v07_goal_lora_train_receipt.json` Gate 3 pass) and uploads all 4-arm receipts (`Arm A` `v0.6.1b` CPU control vs. `Arm B` `v0.7.0` CPU + pinned `v0.4` Fork-JEPA vs. `Arm C` `v0.7.0` Zero-Shot 31B VLM vs. `Arm D` `v0.7.0` Full + 8-Family Goal-LoRA) to the dedicated prefix `gs://<BUCKET>/darksnail-runs/v07-phase2`.

---

## 4. Verification Commands

```bash
# Gate 1: Full 7-suite CPU unit, curriculum & integrity gate
python -m pytest \
  tests/test_v07_falsification_click.py \
  tests/test_v06_macro_causal.py \
  tests/test_v05_goal_solver.py \
  tests/test_jepa_sidecar_v04.py \
  tests/test_arc3_system2.py \
  tests/test_arc3_system2_r4.py \
  tests/test_synthetic_pomdp_curriculum.py -q

# Gate 1: Headless notebook --params-json + --dry-run check
python scripts/gcp_gpu_runner/run_headless_notebook.py \
  --notebook notebooks/darksnail_v07_falsification_click_colab.ipynb \
  --model-dir /mnt/models/gemma-4-31B-it \
  --output-dir results/gcp_dry_run_v07 \
  --gcs-upload "gs://<BUCKET>/darksnail-runs/v07-dry-run" \
  --params-json '{"SMOKE_TEST":false,"ARC3_SEED":0,"MAX_ACTIONS":1000,"RUN_GOAL_LORA_TRAIN":true,"RUN_EVAL_ARMS":false}' \
  --dry-run

# Gate 1: GFM/KaTeX 22-rule math compliance audit
python scripts/audit_gfm_math.py docs/DARKSNAIL_V07_FALSIFICATION_CLICK.md

# Gate 2: Local 25-game CPU Arm B (Online Fork-JEPA)
python scripts/evaluate_darksnail_arc3.py \
  --condition darksnail_v2_arc3 \
  --system2-mode symbolic_offline \
  --enable-jepa-sidecar \
  --enable-v05-stall-solver \
  --enable-v06-macro-causal \
  --enable-v07-falsification-click \
  --seed 0 --max-actions 1000
```
