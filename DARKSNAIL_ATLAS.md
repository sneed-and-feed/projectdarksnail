# DarkSnail Atlas: Unified Theorem-to-Silicon Verification Matrix

## 1. Executive Summary

The **Project DarkSnail** ecosystem unites relational foundation world modeling, a universal proof-carrying SIMD kernel (`triad-core`), sub-35% causal attention sparsity, embodied visuomotor manipulation, Level-3 tick microstructure tomography, optical relative guidance and navigation, anisotropic topology optimization, non-symmetric magnetohydrodynamic equilibrium, ocean acoustic tomography, crust-to-core 3D seismic raytracing and early warning, time-domain astrophysics, 1D chromosomal copy-number detection, deterministic 128 Hz multiplayer netcode with anti-DMA observational non-interference, a coupled Box/Simplex × Multi-Stiefel quasi-Newton optimizer (`fortchuck`), and a zero-dependency pure-Rust seismological workbench (`earthsnail`) into a single machine-verified **15-repository architecture** (`projectdarksnail` Hub + `triad-core` Universal Kernel + **13 standalone domain Spokes**).

Across the ecosystem, `14 / 15` repositories carry machine-checked `0 sorry` Lean 4 formalizations (`projectdarksnail` `v0.8.1` on Lean 4 `v4.36.0` with `193` public `theorem` declarations across `3,929` LOC in `OcclusionTriad.lean`, `BlockBridge.lean`, `ColdKVBitPlane.lean`, and `WeightSpaceSurgery.lean`; the `13` sibling Lean spokes on `v4.34.0-rc2`, `autoImplicit = false`, pinned Mathlib `de2ef682`, standard axioms only: `OcclusionTriad.lean`, `TriadCore.lean`, `NetSnail.lean`, and `Fortchuck.lean`), while `earthsnail` (`v0.1.0`) is pure Rust (`0` external runtime crates, `5/6` `#![forbid(unsafe_code)]`) verified via its 5-gate Miri (`0` UB) / proptest / `0-ULP` lockstep stack. Static-arena crates are evaluated via 50M-reference set-associative LRU cache simulation against Broadcom BCM2712 Cortex-A76 cache geometry (not measured on physical Raspberry Pi 5 hardware), audited for zero dynamic heap allocations across PE/ELF/Mach-O symbol tables, and benchmarked against physical and empirical ground truth.

```text
                        [Project DarkSnail Hub v0.8.1]
   (Relational Sheaf, Beltrami Shell, Block-Bridge, JEPA, Click Laws & pass@4)
                                   │
                        [triad-core Universal ABI v0.1.2]
       (Lean 4 1,198 LOC + #![no_std] Quad-SIMD Arena: 894,912 B)
                                   │
    ┌──────────────────────────────┼──────────────────────────────┐
    ▼                              ▼                              ▼
[RoboSnail v0.1.2]           [Stylo v0.2.2 6-DOF GNC]        [LOB-Triad v0.1.2]
Embodied Robotics            EO/IR Autonomous Intercept      Microstructure L3
731 KB Arena / 60 Hz         678 KB / 0 Weights / 0 Swaps    255 KB / 135k ticks/s
    │                              │                              │
    ├──────────────────────────────┼──────────────────────────────┤
    ▼                              ▼                              ▼
[TopoSnail v0.2.2 & BMHD]    [G3VM v0.7.0 & QuakeSnail]      [OATSE v0.2.1]
3D MHD & TTI Topology        Crust-to-Core 3D & Live EEW     Ocean Acoustic & SAS
1.47 MB / b2 = 0             1.76 MB / 96.8% RMSE Drop       1.60 MB / Zero Ringing
    │                              │                              │
    ├──────────────────────────────┼──────────────────────────────┤
    ▼                              ▼                              ▼
[AstroSnail v0.2.2]          [CellSnail v0.3.2]              [NetSnail v0.2.2]
Time-Domain Sky & Web        1D Chromosomal CNV Engine       128 Hz Causal Netcode & PVS
1.01 MB / Kepler & 2MASS     1.30 MB / 0.04073% LLd          1.57 MB / 0-ULP / 0 DMA Leak
    │                              │                              │
    ├──────────────────────────────┴──────────────────────────────┤
    ▼                                                             ▼
[Fortchuck v0.2.2]                                      [EarthSnail v0.1.0]
Fortran 2018 / C99 / OpenMP                             Pure-Rust Seismology Workbench
0-Alloc work/iwork / 2,074 LOC Lean                     3.68 MiB RSS (53.2x vs ObsPy) / Miri 0 UB
    │                                                             │
    └──────────────────────────────┬──────────────────────────────┘
                                   ▼
                 [Theorem-to-Silicon Verification Layer]
      Lean 4 (14/15, 0 sorry) // Miri 0 UB // BCM2712 Cache Sim (< 0.06% LLd) // 0 Alloc
```

---

## 2. Mathematical Foundations: The Core Theorem Hierarchy

The mathematical core of DarkSnail is formalized across `14 / 15` repositories: the hub (`projectdarksnail` `v0.8.1` on `leanprover/lean4:v4.36.0`: `formalization/OcclusionTriad.lean` `2,113` LOC / `54` public thms + `25` lemmas, `formalization/BlockBridge.lean` `864` LOC / `59` thms, `formalization/ColdKVBitPlane.lean` `558` LOC / `45` thms, and `formalization/WeightSpaceSurgery.lean` `394` LOC / `35` thms — **`193` public `theorem` decls total**, `195` including `2` private helpers, `3,929` LOC, `0 sorry`, `0` warnings), universal kernel (`triad-core/formalization/TriadCore.lean`, `1,198` LOC, `45` thms, Theorems `2.1`–`2.11`), and 12 domain spokes (`OcclusionTriad.lean`, `netsnail/formalization/NetSnail.lean`, and `fortchuck/formalization/Fortchuck.lean`). All `13` sibling Lean 4 spokes compile under `leanprover/lean4:v4.34.0-rc2`, `autoImplicit = false`, and pinned Mathlib (`de2ef682`) with `0 sorry`, `0` warnings, and standard kernel axioms only (`earthsnail` `v0.1.0` is pure Rust verified via its 5-gate Miri `0` UB / proptest / `0-ULP` lockstep stack).

### Theorem 2.1: Skew-Symmetric Triad Antisymmetry

For any structural mode $i$ and competing states $c_1, c_2 \in \mathrm{Fin}\,C$, the skew-symmetrized interaction tensor:

```math
S(W, i, c_1, c_2) = W(i, c_1, c_2) - W(i, c_2, c_1)
```

satisfies strict antisymmetry under index swap:

```math
S(W, i, c_2, c_1) = -S(W, i, c_1, c_2)
```

and self-interaction vanishes identically:

```math
S(W, i, c_1, c_1) = 0
```

- **Formal Symbols**: `skew_triad_swap_neg`, `skew_triad_self_zero`
- **Ecosystem Realization**: `darksnail/readout.py`, `triad-core/rust/triad_core_rs/src/lib.rs`, `robosnail/rust/robosnail_rs/src/lib.rs`, `lob-triad/rust/lob_triad_rs/src/lib.rs`

### Theorem 2.2: Exact Tie-Breaking of Symmetric Readout Collisions

Let baseline logit vector $\ell_{\mathrm{sym}}$ tie on two competing candidates with equal baseline scores:

```math
\ell_{\mathrm{sym}}(c_1) = \ell_{\mathrm{sym}}(c_2)
```

In a two-mode collision state with active mode weight $\beta > 0$ and collision amplitude $\alpha > 0$, the bilinear triad shift generates an exact antisymmetric margin:

```math
\ell_{\mathrm{post}}(c_1) - \ell_{\mathrm{post}}(c_2) = 2 \beta \alpha \bigl(W(i_0, c_2, c_1) - W(i_0, c_1, c_2)\bigr)
```

whenever the mode priority condition holds:

```math
W(i_0, c_2, c_1) > W(i_0, c_1, c_2) \implies \ell_{\mathrm{post}}(c_1) > \ell_{\mathrm{post}}(c_2)
```

resolving ambiguous collisions deterministically with zero drift.

- **Formal Symbol**: `occlusion_triad_breaks_symmetric_tie`
- **Ecosystem Realization**: `darksnail/arc3.py`, `stylo/darksnail/tracker.py`, `quakesnail/core/association.py`, `astrosnail/astrometry.py`

### Theorem 2.3: Pointwise Tangent Orthogonality and Zero Radial Energy Growth

For any structural mode $u$, probability state $v$, and interaction tensor $W$, the inner product of $v$ with the bilinear triad shift vanishes identically:

```math
\sum_{k \in \mathrm{Fin}\,C} v_k \cdot B_W(u, v)(k) = 0
```

For continuous-time recurrent state $\dot z_L = B_W(z_H, z_L)$, the radial energy growth rate satisfies:

```math
\langle z_L, \dot z_L \rangle = 0
```

- **Formal Symbol**: `darksnail_readout_energy_conservation`
- **Ecosystem Realization**: `darksnail/shell.py`, `triad-core/triad_core/operators.py`, `stylo/darksnail/tracker.py`, `robosnail/rust/robosnail_rs/src/lib.rs`

### Theorem 2.4: Step-0 System 1 Homotopy Equivalence

At initial parameterization $W = 0$ and $\Delta_{\mathrm{sym}} = 0$, the full DarkSnail readout reduces identically to pretrained baseline logits:

```math
\ell_{\mathrm{DS}}(\ell_{\mathrm{S1}}, 0, 0, u, v, k) = \ell_{\mathrm{S1}}(k)
```

- **Formal Symbol**: `darksnail_step0_system1_homotopy`
- **Ecosystem Realization**: `darksnail/gemma4.py`, `stylo/darksnail/gnc_6dof.py`

### Theorem 2.5: 2D Axial RoPE Medoid Invariance and Patch Attenuation

In 2D axial coordinates $(y, x)$, selecting a 2D medoid key preserves exact relative rotary displacement:

```math
\langle \mathcal R_{y_q, x_q} q, \mathcal R_{y^\ast, x^\ast} k \rangle = \langle q_y, \mathcal R_{y^\ast - y_q} k_y \rangle + \langle q_x, \mathcal R_{x^\ast - x_q} k_x \rangle
```

while arithmetic patch averaging across distinct 2D grid phases strictly attenuates the squared key norm:

```math
\left\|\mathrm{rope2dPatchAvg}(\theta_{y,1}, \theta_{x,1}, \theta_{y,2}, \theta_{x,2}, k_y, k_x)\right\|^2 < \|(k_y, k_x)\|^2
```

- **Formal Symbols**: `rope2d_medoid_relative_invariance`, `rope2d_arithmetic_norm_lt`
- **Ecosystem Realization**: `darksnail/gemma4.py`, `stylo/rust/darksnail_tracker_rs/src/lib.rs`, `astrosnail/astrometry.py`

### Theorem 2.6: Multi-Step Unrolled Slow-Fast Spherical Invariance

Across any $T$-step unrolled Slow-Fast spherical triad cascade, retracted state energy is preserved:

```math
\|\tilde v_L^{(T)}\|^2 = \|v_L^{(0)}\|^2
```

and at $W_{\mathrm{rec}} = 0$, the unrolled cascade reduces identically to the System 1 carry trajectory:

```math
z^{(T)}(W_{\mathrm{rec}} = 0) \equiv z_{\mathrm{S1}}^{(T)}
```

- **Formal Symbols**: `darksnail_multistep_spherical_invariance`, `darksnail_multistep_step0_homotopy`
- **Ecosystem Realization**: `darksnail/shell.py`, `triad-core/rust/triad_core_rs/src/lib.rs`, `robosnail/rust/robosnail_rs/src/lib.rs`

### Theorem 2.7: SO(6) Kelvin-Mandel Stiffness Conservation and Discrete Morse Shielding

For any orthogonal 6D Kelvin-Mandel rotor $M \in \mathrm{SO}(6)$ and stiffness tensor $C$:
1. Elastic strain energy is preserved under rotated strain:

```math
\varepsilon^\top (M C M^\top) \varepsilon = (M^\top \varepsilon)^\top C (M^\top \varepsilon)
```

2. Strict coercivity modulus $\mu_{\min} > 0$ and tensor trace $\mathrm{Tr}(M C M^\top) = \mathrm{Tr}(C)$ are strictly conserved.
3. The 3-point discrete Morse impulse gate:

```math
I_{\mathrm{Morse}}(v, z) = (v(z) - v(z - 1)) \cdot (v(z) - v(z + 1))
```

strictly rejects monotone ramps and flat washout steps ($I_{\mathrm{Morse}} \le 0$), while recovering isolated spikes and 1D focal amplicons at 100% amplitude.

- **Formal Symbols**: `kelvinMandelDipRotor_orthonormal`, `elasticEnergy6_rotateStiffness6`, `so6_stiffness_preserves_pos_def`, `so6_stiffness_trace_conservation`, `morseImpulse_iff_strict_extremum`, `caliper_morse_rejects_washout_step`, `caliper_morse_shields_thin_stringer`
- **Ecosystem Realization**: `triad-core`, `toposnail`, `g3vm`, `oatse`, `quakesnail`, `lob-triad`, `astrosnail`, `cellsnail`

### Theorem 2.8: 3D Ideal MHD / Stellarator Isomorphism and Relaxed-Flow MRxMHD

1. The $C = 3$ Levi-Civita triad operator is identically the 3D vector cross product:

```math
B_{W_{\mathrm{LC}}}(u, v) = u \times v
```

2. Ideal MHD static force balance ($\mathbf{J} \times \mathbf{B} = \nabla p$) is in exact bijective, involutive correspondence with steady Euler hydrodynamics ($\boldsymbol{\omega} \times \mathbf{u} = -\nabla H$).
3. Magnetic flux-surface tangency ($\mathbf{B} \cdot \nabla\psi = 0$) is equivalent to triad orthogonality.
4. Non-stellarator-symmetric parity perturbation $\delta z(\tau_0) = \tau_0 B_W(u, v)$ breaks resonant mode ties while maintaining exact flux-surface confinement.
5. In Relaxed-Flow MRxMHD with sub-Alfvénic Mach flow ($M^2 < 1$), collinear Beltrami fields have vanishing interior Lorentz force, and the interface Bernoulli jump:

```math
p_2 - p_1 = \frac{(1 + M_1^2) B_1^2 - (1 + M_2^2) B_2^2}{2}
```

reduces identically to static Taylor-Hudson relaxation at zero flow ($M_1 = M_2 = 0$).

- **Formal Symbols**: `cross3_eq_triadOperator`, `mhd_euler_force_balance_bijection`, `mhd_flux_surface_confinement_iff`, `stellarator_parity_breaks_tie_and_conserves_flux`, `stellarator_zero_torsion_homotopy_iff`, `sub_alfvenic_beltrami_homotopy_zero_flow`, `beltrami_cross_helicity_collinear_lorentz_vanishes`, `mrxmhd_flow_bernoulli_jump_conservation`, `kam_sub_alfvenic_ellipticity_and_gap`
- **Ecosystem Realization**: `bmhd/bmhd/engine.py`, `toposnail/toposnail/stellarator_coupling.py`

### Theorem 14: `Drift-JEPA` Spherical Tangent Recovery & Fork-JEPA Confound Cancellation (`v0.4.0`)

1. For any nonzero unit-sphere vector $v \in \mathbb R^M$ ($v \neq 0$) and excess drift vector $d \in \mathbb R^M$, the spherical tangent projection onto $T_v S^{M-1}$ satisfies exact orthogonality:

```math
\left\langle v, \, d - \frac{\langle d, v \rangle}{\lVert v \rVert_2^2} v \right\rangle = 0
```

2. At recovery gain $\eta = 0$, both the unretracted `Drift-JEPA` tangent recovery update and its spherical retraction equal $v$ identically.
3. For any causal state-action map $f(s, a)$ and shared additive state confound $b(s)$, cloned-state fork differences cancel $b(s)$ identically:

```math
\bigl(f(s, a_1) + b(s)\bigr) - \bigl(f(s, a_2) + b(s)\bigr) = f(s, a_1) - f(s, a_2)
```

- **Formal Symbols**: `spherical_tangent_recovery_orthogonal`, `drift_recovery_step0_homotopy`, `fork_difference_cancels_shared_background` (`formalization/OcclusionTriad.lean`, Lean 4 `v4.36.0`)
- **Ecosystem Realization**: `darksnail/jepa_sidecar.py` (`SphericalForkJEPASidecar`, `DriftRecoveryPool`, `VLJEPACallosalGate`)

### Theorems 15–17: Palette-Role Equivariance, Mirage Elimination & Best-of-K / Playfield Soundness

1. **Theorem 15 (`role_extracted_goal_distance_perm_invariant`, `causal_subgoal_stack_bounded_overhead`):** Coordinate-order color-role extraction is strictly `S_16`-equivariant on raw grids, and TTL-gated `CausalSubgoalStack` traces perform at most `K_max * T` guided steps with zero infinite loops.
2. **Theorem 16 (`mirage_falsification_bounded_detours`, `mirage_falsification_eventual_valid_goal`):** Latch-scoped empirical sufficiency falsification bounds total mirage detours by `|M| * |Q|` over finite predicate pool `M` and latch space `Q`, stabilizing in finite time while never falsifying sufficient goals.
3. **Theorem 17 (`greedy_anchored_best_of_k_sound_dominance`, `playfield_subgrid_retrodiction_invariance`):** First-verified non-falsified selection over a greedy-anchored candidate list preserves exact `K = 1` greedy hits with zero false-positive inflation and monotonic `pass@K` coverage dominance; playfield-scoped click laws remain pixel-identical under arbitrary exogenous HUD/clock perturbations outside playfield `P` and return `none` outside `P`.

- **Formal Source**: `formalization/OcclusionTriad.lean` (Lean 4 `v4.36.0`, standard axioms only)
- **Ecosystem Realization**: `darksnail/goal_distiller_v5.py`, `darksnail/macro_options_v6.py`, `darksnail/click_laws_v7.py`, `darksnail/arc3_system2.py`, `darksnail/arc3_agent.py`

### Theorems 3.1–3.4: Block-Bridge Sparse Attention (`formalization/BlockBridge.lean`)

At high compression ratios ($r \ge 5$), causal query blocks routed solely by smooth low-frequency block centroids suffer needle blindspots under uniform high-frequency distractors. Bridge-Aware calibration injects local high-frequency salience spikes alongside medoid block keys while bounding total active key-value blocks strictly beneath `< 35%` of sequence length (`block_sparse_budget_lt_35pct`).

---

## 3. Microarchitecture and Static `#![no_std]` Rust Arenas

Every real-time Rust crate in the ecosystem executes inside a pre-allocated static arena adhering to `#![no_std]` zero-heap disciplines. All arenas are aligned to 64-byte cache line boundaries.

| Repository | Static Arena / Workspace Struct | Size / Footprint | SRAM / Memory Budget | Memory Alignment | Dynamic Heap Allocs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `projectdarksnail` (`v0.8.1`) | `SparseRouteArena` | 796,096 B (`777.44 KB`, `MAX_S=16384`) | 1.00 MB | 64-byte | 0 alloc |
| `triad-core` (`v0.1.2`) | `TriadUniversalArena` (`24` partitions) | 894,912 B (`873.94 KB`) | 1.20 MB (`1,258,291 B`) | 64-byte | 0 alloc |
| `stylo` (`v0.2.2`) | `TrackerStateArena` (`15` fields) | 677,952 B (`662.06 KB`) | 1.20 MB (`1,258,291 B`) | 64-byte | 0 alloc |
| `robosnail` (`v0.1.2`) | `RoboSnailArena` (`19` partitions) | 731,456 B (`714.31 KB`) | 2.00 MB | 64-byte | 0 alloc |
| `lob-triad` (`v0.1.2`) | `LOBStateArena` | 254,720 B (`248.75 KB`) | 1.50 MB | 64-byte | 0 alloc |
| `toposnail` (`v0.2.2`) | `TopoStateArena` (`15` partitions) | 1,472,448 B (`1,437.94 KB`) | 1.50 MB (`1,572,864 B`) | 64-byte | 0 alloc |
| `quakesnail` (`v0.1.2`) | `QuakeSnailArena` | 1,758,016 B (`1,716.81 KB`) | 2.00 MB (`2,097,152 B`) | 64-byte | 0 alloc |
| `astrosnail` (`v0.2.2`) | `AstroSnailArena` | 1,012,352 B (`988.63 KB`) | 1.50 MB | 64-byte | 0 alloc (`10k`-iter audit) |
| `cellsnail` (`v0.3.2`) | `CellSnailArena` | 1,303,360 B (`1,272.81 KB`) | 2.00 MB | 64-byte | 0 alloc |
| `netsnail` (`v0.2.2`) | `NetTwinArena` (`8` partitions, `320 KB` L2) | 1,572,864 B (`1,536.00 KB`) | 2.00 MB | 64-byte | 0 alloc |
| `fortchuck` (`v0.2.2`) | Caller-supplied `work`/`iwork` (`96B`/`88B` structs) | Caller-bounded | Zero-alloc F2018 kernel | Natural / ABI | 0 heap/pack/IO (`nm -u`) |
| `earthsnail` (`v0.1.0`) | `ScratchWorkspace` (`0` ext runtime crates) | `3.68 MiB` cold RSS | `53.2x` below ObsPy (`195.60 MiB`) | Natural / SIMD | Miri `0` UB + `0-ULP` |

*(Streaming volumetric spokes `g3vm` `v0.7.0` (`42.7–97.1 KB` LET heap), `bmhd` `v0.4.0` (`2.33 MB` active `tracemalloc`), and `oatse` `v0.2.1` (`1.30–1.60 MB` active `tracemalloc`) evaluate 3D/4D fields via matrix-free `chunk_z = 16` Z-slab streaming strictly inside the `< 35 MB` edge SWaP-C envelope).*

---

## 4. Broadcom BCM2712 Cortex-A76 Cache Simulation Telemetry

Cache residency verification was conducted via 50,000,000-reference set-associative LRU/PLRU cache simulation against Broadcom BCM2712 Cortex-A76 cache geometry (`scripts/verify_bcm2712_cache.py` and `triad-core/scripts/verify_bcm2712_arena.py`; simulated against BCM2712 cache geometry, not measured on physical Raspberry Pi 5 hardware).

### Simulated Cache Hierarchy Specifications
- **L1 Data Cache (L1d)**: 64 KB, 4-way set associative, 64-byte line size (256 sets)
- **L2 Cache**: 512 KB private per core, 8-way set associative, 64-byte line size (1024 sets)
- **L3 Cache (LLd)**: 2.0 MB (`triad-core`, 2,048 sets) / 4.0 MB (`verify_bcm2712_cache.py`, 4,096 sets) shared, 16-way set associative, 64-byte line size
- **Simulation Scale**: 50,000,000 simulated memory references per arena
- **Hard Requirement**: Simulated LLd miss rate `< 0.100%` across all static arenas

### Simulated Cache Verification Results

| Repository | Arena Struct | Size (KB) | Total References | L1d Hit Rate | L2 Hit Rate | L3 Hit Rate | LLd Miss Rate (Sim) | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `projectdarksnail` (`v0.8.1`) | `SparseRouteArena` | 777.44 KB | 50,000,000 | 85.68% | 80.92% | 99.09% | 0.02488% | PASS (`< 0.100%`, cache sim) |
| `triad-core` (`v0.1.2`) | `TriadUniversalArena` (`24` partitions) | 873.94 KB | 50,000,000 | 93.37% | 72.39% | 98.47% | 0.02797% (`0.0280%`) | PASS (`< 0.050%`, cache sim) |
| `stylo` (`v0.2.2`) | `TrackerStateArena` (`15` fields) | 662.06 KB | 50,000,000 | 68.46% | 88.38% | 99.42% | 0.02119% | PASS (`< 0.100%`, cache sim) |
| `toposnail` (`v0.2.2`) | `TopoStateArena` (`15` partitions) | 1437.94 KB | 50,000,000 | 14.27% | 43.25% | 99.91% | 0.04601% | PASS (`< 0.050%`, cache sim) |
| `robosnail` (`v0.1.2`) | `RoboSnailArena` (`19` partitions) | 714.31 KB | 50,000,000 | 81.03% | 76.47% | 99.49% | 0.02286% | PASS (`< 0.100%`, cache sim) |
| `lob-triad` (`v0.1.2`) | `LOBStateArena` | 248.75 KB | 50,000,000 | 85.30% | 99.95% | 0.00% | 0.00796% | PASS (`< 0.100%`, cache sim) |
| `quakesnail` (`v0.1.2`) | `QuakeSnailArena` | 1716.81 KB | 50,000,000 | 58.90% | 71.66% | 99.53% | 0.05494% | PASS (`< 0.100%`, cache sim) |
| `cellsnail` (`v0.3.2`) | `CellSnailArena` | 1272.81 KB | 50,000,000 | 45.44% | 70.37% | 99.75% | 0.04073% | PASS (`< 0.050%`, cache sim) |
| `netsnail` (`v0.2.2`) | `NetTwinArena` | 1536.00 KB | 50,000,000 | 72.15% | 98.57% | 97.42% | 0.01029% | PASS (`< 0.100%`, cache sim) |

### Cache Simulation Analysis
- **Zero Capacity Evictions in L3**: Because each static arena fits within modeled on-chip L3 SRAM, steady-state capacity evictions to external LPDDR4X DRAM are strictly zero.
- **Pure Compulsory Misses**: Simulated LLd misses (e.g., exactly `13,983` cold cache-line fills across all `13,983` lines of `TriadUniversalArena`) correspond strictly to cold cache-line compulsory fills at initialization.

---

## 5. Static Allocator Audit (Zero Dynamic Heap Allocations)

Static binary import-table analysis (`PE`, `ELF`, `Mach-O`) confirms zero dynamic heap allocator imports across all compiled release `#![no_std]` libraries:

| Repository | Compiled Binary Target & ANSI C Header | Dynamic Heap Allocators Imported | Exported C-ABI / WASM Surface | Audit Result |
| :--- | :--- | :--- | :--- | :--- |
| `projectdarksnail` (`v0.8.1`) | `darksnail_sparse_rs` (`darksnail_sparse.h`) | 0 (`malloc`, `calloc`, `realloc` absent) | `apply_darksnail_block_bridge_i32`, `compute_knope_beltrami_salience_f32`, `apply_morse_mad_gate_f32` (`0` allocs) | ZERO ALLOC VERIFIED |
| `triad-core` (`v0.1.2`) | `triad_core_rs` (`triad_core.h`) | 0 (`malloc`, `free`, `calloc`, `realloc`, `HeapAlloc`, `__rust_alloc` absent) | `25` C-ABI symbols (`17` canonical + `8` aliases) | MIRI 0-UB / ZERO ALLOC |
| `stylo` (`v0.2.2`) | `darksnail_tracker_rs` (`darksnail_tracker.h`) | 0 (`malloc`, `calloc`, `realloc`, `HeapAlloc` absent) | `15` C-ABI symbols (`tracker_step_frame`) | MIRI 0-UB / ZERO ALLOC |
| `toposnail` (`v0.2.2`) | `toposnail_rs` (`toposnail.h`) | 0 (`malloc`, `calloc`, `realloc`, `HeapAlloc` absent) | `13` C-ABI symbols (`toposnail_step_iter`) | MIRI 0-UB / ZERO ALLOC |
| `robosnail` (`v0.1.2`) | `robosnail_rs` (`robosnail.h`) | 0 (`malloc`, `calloc`, `realloc`, `HeapAlloc` absent) | `11` C-ABI symbols (`robosnail_process_cable_glare`) | MIRI 0-UB / ZERO ALLOC |
| `lob-triad` (`v0.1.2`) | `lob_triad_rs` (`lob_triad.h`) | 0 (`malloc`, `calloc`, `realloc`, `HeapAlloc` absent) | `10` C-ABI symbols (`lob_arena_process_tick`) | MIRI 0-UB / ZERO ALLOC |
| `quakesnail` (`v0.1.2`) | `quakesnail_rs` (`quakesnail.h`) | 0 (`malloc`, `calloc`, `realloc`, `HeapAlloc` absent) | `12` C-ABI symbols (`quakesnail_process_station_waveform`) | MIRI 0-UB / ZERO ALLOC |
| `astrosnail` (`v0.2.2`) | `astrosnail_rs` (`astrosnail_core.h`) | 0 (`malloc`, `calloc`, `realloc`, `HeapAlloc` absent) | `18` C-ABI symbols (`astrosnail_step_frame`, `10k`-iter audit) | MIRI 0-UB / ZERO ALLOC |
| `cellsnail` (`v0.3.2`) | `cellsnail_rs` (`cellsnail_rs.h`) | 0 (`malloc`, `calloc`, `realloc`, `HeapAlloc` absent) | `34` C-ABI symbols (`morse_gate_genomic_f32`) | MIRI 0-UB / ZERO ALLOC |
| `netsnail` (`v0.2.2`) | `netsnail_rs` (`net_twin.h`, `PE32+` & `WASM32`) | 0 (`malloc`, `calloc`, `realloc`, `HeapAlloc`, `__rust_alloc` absent) | `26` C-ABI / `27` WASM32 entry points | MIRI 0-UB / ZERO ALLOC |
| `fortchuck` (`v0.2.2`) | `libfortchuck` (`fortchuck.h`, `8/8` F2018 objs) | 0 heap / pack / IO symbols (`nm -u` verified) | `8` C-ABI symbols (`96B`/`88B` ABI structs, `16`-thread OpenMP) | ZERO ALLOC VERIFIED |
| `earthsnail` (`v0.1.0`) | `earthsnail` (`33` C-ABI / `36` WASM `+simd128`) | `0` external runtime crates (`5/6` `#![forbid(unsafe_code)]`) | `33` C-ABI / `36` WASM32 (`ScratchWorkspace`, Miri `0` UB) | MIRI 0-UB VERIFIED |

All stepping loops operate exclusively on pointers to pre-allocated static arenas or stack registers, guaranteeing deterministic Worst-Case Execution Time (WCET) free from heap fragmentation, lock contention, or garbage collection jitter.

---

## 6. Cross-Ecosystem Empirical Benchmarks Matrix

| Repository & Domain | Baseline Reference | DarkSnail Empirical Result | Performance Delta / Key Invariant | Benchmark Artifact |
| :--- | :--- | :--- | :--- | :--- |
| `projectdarksnail` ARC-AGI-1 | System 1 (`0.50 / 400` = `0.125%`) & `brain-ai` S2 (`16.50 / 400` = `4.125%`) | Project DarkSnail (`38.00 / 400` = `9.500%`, `38` strict all-pair tasks, `419 / 419` eval shapes) | `+23 / -0` vs. S2 (`p = 2.38e-7`); `393 / 416` (`94.47%`) train-split shape generalization | `results/darksnail_arc_evaluation_summary.json` |
| `projectdarksnail` Gemma 4 Sparse & Cold-KV | `v4_triad@5`: `29.85 F1` (`0.0%` unshielded needle); Vanilla `256K` Cold-KV: `0.487 ms` / `416 MB` | `darksnail@5`: `100%` NIAH (`r=2..5`), `49.40` / `47.38` QASPER F1; `256K` `EXPAND=12`+Morse `0.279 ms` / `92.5 MB`; `32K` Fable `CLEAN_PASS` | `+32.0 pp` NIAH at `r=5`, `4.50x` less PCIe traffic & `1.75x` faster at `256K` (`0 B` SSD writes), `100/100` exact `Q8_0` argmax | `cold_kv_64k_256k_receipt.json`, `fable_twohop_eval_receipt.json` |
| `projectdarksnail` (`v0.8.1`) ARC-AGI-3 | Random Legal (`2 / 183`), Unshielded Greedy (`1 / 183`), & CPU control (`71 / 183`) | Full Canonical 8-Family LoRA + `pass@4` + Click Laws (`72 / 183` = `39.34%`, `5 / 25` wins, `22.7601%` RHAE, `73 / 183` disjoint union with ZS arm) | `0` regressions across 25 games, `13` cumul. / `5` active `@goal_*` rules, `17,543` playfield click preds, `93.75%` LoRA val (`val_loss = 0.08945`) | `results/v081_best_of_k_click_rtx6000_20261230/four_arm_v08_ablation_receipt.json` |
| `triad-core` (`v0.1.2`) 6-Vertical Kernel | Vectorized NumPy reference operators | 6/6 verticals passing in `894,912 B` (`24`-partition) static arena; `17.16x` geomean SIMD speedup (up to `56.00x`) | `0` track swaps, `0.000e+00` Cayley drift, Miri `0` UB, `17` PBT, `8/8` mutants, `0.0280%` (`0.02797%`) LLd sim | `triad_core_audit_summary.json` |
| `stylo` (`v0.2.2`) EO/IR & 6-DOF GNC | Kalman/IoU (`77` swaps) & neural RPO policies | `9,406 FPS` Rust SIMD (`0` swaps); `0.04956 m` terminal miss | `0` neural weights, `0.0155 m/s` soft-docking, `65` tests (`16` lib + `21` PBT + `28` py), Miri `0` UB | `stylo_6dof_gnc_summary.json` |
| `robosnail` (`v0.1.2`) Manipulation | Specular floor glare failure & actuator wear drift | `1.0000` (`100%`) 2mm cable spike recovery; `0.000e+00` rotor drift | Exact `SO(16)` online Cayley TTT, `6` lib + `8` PBT + `6` py, Miri `0` UB, `6/6` mutants | `robosnail_evaluation_summary.json` |
| `lob-triad` (`v0.1.2`) L3 Order Book | Spoof-polluted `OFI_raw = -20,000` & `10k` ticks/s target | `135,985` ticks/s (`255 KB` arena); `OFI_purified = +19,800` | `100%` (`502/502`) glitch rejection, `11` lib + `12` PBT + `13` py, Miri `0` UB, `6/6` mutants | `lob_triad_evaluation_summary.json` |
| `toposnail` (`v0.2.2`) 3D Bionic CAD | Isotropic SIMP checkerboard & trapped `beta_2` voids | `0` trapped cavities (`b_2 = 0`), `86.6%` compliance reduction | Blind `.STL`/`.OBJ` streaming (`< 35 MB` RAM), `8` lib + `8` PBT + `74` py, Miri `0` UB | `stellarator_bionic_coupling_summary.json` |
| `quakesnail` (`v0.1.2`) Live 3D EEW | Legacy GlobalQuake (`41.34 km` error, `countFelt` heuristics) | `0.0012 km` 3D error (`94.6%`–`96.8%` Mode B RMSE reduction) | `0` false glitch triggers on `10,000` spikes, `10` lib + `12` PBT + `307` py, Miri `0` UB | `quakesnail_evaluation_summary.json` |
| `g3vm` (`v0.7.0`) Utah FORGE & Lunar | Straight ray (`0.1506 km` FORGE, `0.5059 km` Lunar ISRU) | Blind 3D LET (`0.0243 km` FORGE, `0.0215 km` Lunar ISRU) | `83.86%` & `95.75%` RMSE reduction (`42.7–97.1 KB` LET heap), `27` pytest | `g3vm_v070_let_benchmark_summary.json` |
| `bmhd` (`v0.4.0`) 3D Stellarator MHD | Axisymmetric/diffusive smoothers across stepped interfaces | Exact Flow-MRxMHD Bernoulli jump (`0.00e+0` interior Lorentz error) | `15/15` Mode B wins across `W7-X`, `HSX`, `NCSX`, `ITER`, `MAST`, `67` pytest | `bmhd_stylo_bridge_summary.json` |
| `oatse` (`v0.2.1`) Ocean Acoustics | Isotropic kriging washout across thermoclines & seabed targets | `100%` proud/buried seabed spike recovery (`1.30–1.60 MB` active heap) | Quarantines `M_2` internal tides while isolating moving UUVs, `25` pytest | `oatse_evaluation_summary.json` |
| `astrosnail` (`v0.2.2`) Sky Survey | Sigma-clip (`10k/10k` false glints) & `PatchAvgKalmanIoU` | `5/5` (`100%`) blind Kepler `SAP_QUALITY` cosmic-ray match; `27/27` wins | `1,088.3 FPS` throughput; `0.000e+00` phase drift, `15` lib + `9` PBT + `749` py, Miri `0` UB | `real_astronomical_smoke_test.json` |
| `cellsnail` (`v0.3.2`) 1D Genomic CNV | Sliding-window smoothers & `HMMcopy` (`F_edge = 0.369`) | `0` spurious ERCC pairs (`GSE118767`); `F_edge = 0.971` focal amplicons | Boundary-pinned 1D CNV (`GSE148673`, `GSE57872`), `22` lib + `15` PBT + `577` py, Miri `0` UB | `cellsnail_evaluation_summary.json` |
| `netsnail` (`v0.2.2`) 128 Hz Netcode | `Naive30Hz_250msRewind` (`100%` behind-wall deaths, `80,355` DMA leak bits) | `0.0%` behind-wall deaths (`50/50`), `0` DMA leak bits, `17.01 us` reconcile | `0-ULP` `x86_64 == Scalar == WASM32 +simd128`, `14` lib + `12` PBT + `26` py, Miri `0` UB | `netsnail_evaluation_summary.json` |
| `fortchuck` (`v0.2.2`) Box/Simplex × Multi-Stiefel | Heap-allocating constrained quasi-Newton solvers | `100%` solve rate (`40`-seed / `3,520`-run blind benchmark), caller-supplied `work`/`iwork` (`0` heap/pack/IO via `nm -u`) | `8` C-ABI (`fortchuck.h`), `16`-thread OpenMP, `58` pytest + F2018, `2,074` LOC Lean 4 | `fortchuck/formalization/Fortchuck.lean` |
| `earthsnail` (`v0.1.0`) Pure-Rust Seismology | ObsPy (`195.60 MiB` cold RSS, Python/C dependency stack) | `ScratchWorkspace` (`3.68 MiB` cold RSS, `0` external runtime crates) | `53.2x` lower RSS, `33` C / `36` WASM (`+simd128`), `113` tests, Miri `0` UB | `earthsnail` (`5`-gate CI) |

---

## 7. Deliverables Index

### Machine-Checked Formal Proofs (`14 / 15` Repos, `0 sorry`, Standard Axioms Only)
- `darksnail` (`v0.8.1`, **Lean 4 `v4.36.0`**): `formalization/OcclusionTriad.lean` (`2,113` LOC, `54` public theorems + `25` lemmas, incl. Theorems 14–17b), `formalization/BlockBridge.lean` (`864` LOC, `59` theorems), `formalization/ColdKVBitPlane.lean` (`558` LOC, `45` theorems), & `formalization/WeightSpaceSurgery.lean` (`394` LOC, `35` public theorems) — **`193` public `theorem` declarations (`195` incl. `2` private helpers), `3,929` LOC, `0 sorry`**
- Sibling Spokes (`13` Lean 4 repos, **Lean 4 `v4.34.0-rc2`**, pinned Mathlib `de2ef682`):
- `triad-core/formalization/TriadCore.lean` (`1,198` LOC, `45` theorems, Theorems `2.1`–`2.11`)
- `stylo/formalization/OcclusionTriad.lean` (`836` LOC, `32` theorems, exact `TrackerStateArena` parity)
- `robosnail/formalization/OcclusionTriad.lean` (`833` LOC, `32` theorems, exact `RoboSnailArena` parity)
- `lob-triad/formalization/OcclusionTriad.lean` (`1,006` LOC, `26` theorems)
- `toposnail/formalization/OcclusionTriad.lean` (`832` LOC, `32` theorems, exact `TopoStateArena` parity)
- `quakesnail/formalization/OcclusionTriad.lean` (`902` LOC, `24` theorems)
- `g3vm/formalization/OcclusionTriad.lean` (`822` LOC, `32` theorems)
- `bmhd/formalization/OcclusionTriad.lean` (`1,006` LOC, `26` theorems)
- `oatse/formalization/OcclusionTriad.lean` (`816` LOC, `32` theorems)
- `astrosnail/formalization/OcclusionTriad.lean` (`697` LOC, `25` theorems)
- `cellsnail/formalization/OcclusionTriad.lean` (`1,367` LOC, `43` theorems)
- `netsnail/formalization/NetSnail.lean` (`421` LOC, `16` theorems, exact `NetTwinArena` parity)
- `fortchuck/formalization/Fortchuck.lean` (`2,074` LOC, `15` headline theorems)
- *(Note: `earthsnail` `v0.1.0` is pure Rust with `0` external runtime crates and `5/6` `#![forbid(unsafe_code)]`, verified via its 5-gate Miri `0` UB / proptest / `0-ULP` lockstep stack rather than Lean 4.)*

### Portable Zero-Install Browser Studios (`6` WebGL2 & `8` HTML5 Canvas)
Self-contained single-file browser workstations (`0` external CDN dependencies; `fortchuck` is a Fortran 2018 / C99 / Python solver with no HTML studio):
- **WebGL2 Studios (`getContext('webgl2')`, 6)**:
  - `robosnail/studio/robosnail_portable_studio.html`: 60 Hz WebGL2 3D kinematic contact-chain sheaf and 2mm cable glare filter
  - `lob-triad/studio/lob_triad_portable_studio.html`: WebGL2 Level-3 limit order book reconstruction and purified OFI studio
  - `quakesnail/studio/quakesnail_portable_studio.html`: WebGL2 3D Earth globe, Wadati-Benioff cutaway, and live P/S ShakeMap HUD
  - `cellsnail/studio/cellsnail_portable_studio.html`: WebGL2 synchronized chromosomal CNV and single-cell genomic workstation
  - `netsnail/studio/netsnail_portable_studio.html`: 128 Hz 4-pane WebGL2 + live WASM32 `+simd128` tactical netcode, behind-cover cutoff, and PCIe DMA inspector studio
  - `earthsnail/studio/earthsnail_portable_studio.html`: WebGL2 + WASM32 (`+simd128`) seismological waveform & spectral workstation
- **HTML5 2D/3D Canvas Studios (`getContext('2d')`, 8)**:
  - `darksnail/studio/darksnail_portable_studio.html`: Offline HTML5 Canvas interactive sparse-attention & ARC-AGI studio
  - `triad-core/studio/triad_core_studio.html`: Offline HTML5 3D Canvas & Telemetry Studio (`894,912 B` 24-partition typed-array arena, 6 verticals, live theorem & 50M-ref BCM2712 cache-sim telemetry)
  - `stylo/studio/darksnail_tracker_studio.html`: 240 Hz HTML5 Canvas MIL-STD-3009 4-quad EO/IR tracker and 6-DOF intercept HUD
  - `toposnail/studio/toposnail_portable_studio.html`: Interactive HTML5 3D Canvas CAD-to-bionic topology optimization workstation
  - `g3vm/studio/g3vm_portable_studio.html`: HTML5 3D Canvas global spherical Earth crust-to-core bent ray paths (`P`, `S`, `PmP`, `PcP`, `PKIKP`)
  - `bmhd/studio/bmhd_portable_studio.html`: HTML5 3D Canvas non-symmetric stellarator flux surfaces, Poincaré maps, and MRxMHD solver
  - `oatse/studio/oatse_portable_studio.html`: HTML5 3D Canvas SOFAR channel ray-fan, thermocline, and SAS seabed impedance studio
  - `astrosnail/studio/astrosnail_portable_studio.html`: HTML5 3D Canvas time-domain light-curve triage, crowded-field astrometry, and 3D cosmic-web studio

### Colab & GCP Cloud Run GPU Notebooks
Self-contained `.ipynb` notebooks in `darksnail/notebooks/` for reproducible remote GPU execution:
- `darksnail/notebooks/darksnail_v08_best_of_k_click_colab.ipynb`: Current ARC-AGI-3 suite (canonical 8-family `Stiefel-LoRA` + greedy-anchored `pass@4` + clock-synced playfield click laws)
- `darksnail/notebooks/darksnail_v07_falsification_click_colab.ipynb`: Empirical mirage falsification, component click laws & 8-predicate Goal-DSL suite
- `darksnail/notebooks/darksnail_v06_macro_causal_colab.ipynb`: Macro-option planner, `CausalSubgoalStack` & `S_16` role abstraction suite
- `darksnail/notebooks/darksnail_v05_goal_solver_colab.ipynb`: Stall-activated goal distiller & 6-schema executable `@goal_*` VLM DSL suite
- `darksnail/notebooks/darksnail_v04_jepa_colab.ipynb`: Wide `SphericalForkJEPASidecar` + `VL-JEPA` callosal gate 4-arm suite
- `darksnail/notebooks/darksnail_weight_space_surgery_overnight_colab.ipynb`: `5-bit (4+1)` LM head, reversible `p-RoPE` surgery, `n=200` QASPER ablation & `Stiefel-LoRA` Loop B
- `darksnail/notebooks/darksnail_weight_space_surgery_colab.ipynb`: Fast validation suite for LM head, surgery & `Stiefel-LoRA`
- `darksnail/notebooks/darksnail_longctx_hyperopt_colab.ipynb`: Tiered Cold-KV (`64K–256K`), `EXPAND=12` + Morse-MAD, Bit-Plane `Q8_0` LM head & `32K` Fable two-hop
- `darksnail/notebooks/darksnail_dec2026_research_colab.ipynb`: NIAH, QASPER, Frozen-KV-Trace & 25-game ARC-AGI-3 GPU suite
- `darksnail/notebooks/darksnail_verified_block_sparse_colab.ipynb`: Verified Global-Layer block-sparse routing evaluation
- `darksnail/notebooks/darksnail_v2_colab.ipynb`: ARC-AGI-1 & LongBench evaluation with `google/gemma-4-31B-it`
- `darksnail/notebooks/darksnail_bridge_aware_r5_colab.ipynb`: Bridge-Aware sparse router calibration at `r >= 5` (`< 35%` KV budget)
- `darksnail/notebooks/darksnail_arc3_colab.ipynb`: Foundational ARC-AGI-3 interactive world-model evaluation

---

## 8. Citation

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
