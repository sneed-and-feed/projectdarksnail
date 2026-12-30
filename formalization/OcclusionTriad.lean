module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Tactic

/-!
# Project DarkSnail: Skew-Symmetric Color-Occlusion Triad & 2D Axial RoPE Coherence

This module formalizes the core mathematical synthesis of **Project DarkSnail**
(System 2 Ultrametric & Continuous-Time Triad Reasoning on ARC-AGI):

1. **Skew-Symmetric Color-Occlusion Antisymmetry (`skew_triad_swap_neg`)**:
   For the skew-symmetrized color-occlusion interaction tensor
   $$S(W, i, c_1, c_2) = W(i, c_1, c_2) - W(i, c_2, c_1),$$
   swapping competing foreground colors $c_1 \leftrightarrow c_2$ strictly negates the interaction
   ($S(W, i, c_2, c_1) = -S(W, i, c_1, c_2)$) and self-interaction vanishes identically
   ($S(W, i, c, c) = 0$).

2. **Exact Tie-Breaking of Symmetric Readout Collisions (`occlusion_triad_breaks_symmetric_tie`)**:
   Whereas any additive or symmetric readout $\ell_{\mathrm{sym}}(c_1) = \ell_{\mathrm{sym}}(c_2)$
   cannot distinguish which of two colliding foreground colors $c_1, c_2$ occludes the other at a
   shared pixel, the DarkSnail bilinear triad readout shift
   $$\ell_{\mathrm{post}}(k) = \ell_{\mathrm{sym}}(k) + B_W(u, v)_k$$
   produces an exact antisymmetric margin
   $$\ell_{\mathrm{post}}(c_1) - \ell_{\mathrm{post}}(c_2)
     = 2 \beta \alpha \bigl(W(i_0, c_2, c_1) - W(i_0, c_1, c_2)\bigr),$$
   strictly breaking the 2-color occlusion tie whenever $W(i_0, c_2, c_1) > W(i_0, c_1, c_2)$.

3. **Zero-Energy-Explosion Orthogonality (`darksnail_readout_energy_conservation`)**:
   By `triad_pointwise_orthogonal`, the DarkSnail triad logit shift is strictly orthogonal to the
   active color probability state $v$ ($\langle v, B_W(u, v) \rangle = 0$), and the Slow-Fast
   ($z_H \to z_L$) recurrent triad pump $\dot{z}_L = B_{W_{\mathrm{rec}}}(z_H, z_L)$ has zero
   radial energy growth ($\langle z_L, \dot{z}_L \rangle = 0$).

4. **Step-0 System 1 Homotopy Equivalence (`darksnail_step0_system1_homotopy`)**:
   At the Step-0 initialization ($\Delta_{\mathrm{sym}} = 0$, $W = 0$), the full DarkSnail readout
   reduces identically to the pretrained System 1 baseline logit $\ell_{\mathrm{S1}}(k)$.

5. **2D Axial RoPE Medoid Invariance & Patch-Averaging Attenuation
   (`rope2d_medoid_relative_invariance`, `rope2d_arithmetic_norm_lt`)**:
   In 2D grid coordinates $(y, x)$, selecting a 2D medoid key preserves exact relative 2D
   rotational displacement $(y^* - y_q, x^* - x_q)$ across both vertical and horizontal axes,
   whereas arithmetic patch averaging across distinct 2D grid phases strictly attenuates the
   squared 2D key norm.

6. **Multi-Step Unrolled Slow-Fast Spherical Invariance & Step-0 Homotopy
   (`darksnail_multistep_spherical_invariance`, `darksnail_multistep_step0_homotopy`)**:
   Across any $T$-step unrolled Slow-Fast spherical triad cascade, the terminal retracted state
   preserves the exact initial squared Euclidean norm and reduces identically to the unmodified
   System 1 trajectory at $W_{\mathrm{rec}} = 0$.

7. **SO(6) Kelvin-Mandel Stiffness Rotor Conservation & Caliper Morse Shielding
   (`kelvinMandelDipRotor_orthonormal`, `elasticEnergy6_rotateStiffness6`,
   `so6_stiffness_preserves_pos_def`, `so6_stiffness_trace_conservation`,
   `morseImpulse_iff_strict_extremum`, `caliper_morse_rejects_washout_step`,
   `caliper_morse_shields_thin_stringer`)**:
   Connecting Project DarkSnail to 3D anisotropic subsurface velocity modeling (`g3vm`),
   6D Kelvin-Mandel orthogonal stiffness rotors preserve elastic strain energy, strict
   positive-definiteness (coercivity), and tensor trace across tilted strata, while the 3-point
   discrete Morse critical-point impulse filter strictly rejects single-sided caliper washout steps
   and monotone compaction ramps while recovering thin-bed stringer spikes at 100% amplitude.

8. **3D Ideal MHD / Stellarator Symmetry-Breaking Isomorphism
   (`cross3_eq_triadOperator`, `mhd_euler_force_balance_bijection`,
   `mhd_flux_surface_confinement_iff`, `stellarator_parity_breaks_tie_and_conserves_flux`,
   `stellarator_zero_torsion_homotopy_iff`)**:
   Establishes the exact isomorphism between the $C = 3$ Levi-Civita instance of `triadOperator`
   and the 3D cross product, proving the involutive force-balance bijection between 3D ideal MHD
   ($\mathbf{J} \times \mathbf{B} = \nabla p$) and steady Euler/Beltrami hydrodynamics
   ($\boldsymbol{\omega} \times \mathbf{u} = -\nabla H$), tangent magnetic flux-surface confinement
   ($\mathbf{B} \cdot \nabla\psi = 0 \iff \langle v, B_W(u, v) \rangle = 0$), non-stellarator-symmetric
   parity tie-breaking across resonant Fourier modes, and exact zero-torsion homotopy
   ($\tau_0 = 0 \iff \delta z = 0$).

9. **Relaxed-Flow MRxMHD Bernoulli Jump & Cross-Helicity Collinearity
   (`flowBeltramiMultiplier`, `sub_alfvenic_beltrami_homotopy_zero_flow`,
   `beltrami_cross_helicity_collinear_lorentz_vanishes`,
   `mrxmhd_flow_bernoulli_jump_conservation`, `kam_sub_alfvenic_ellipticity_and_gap`)**:
   Extends static Taylor-Woltjer Beltrami relaxation to Multi-Region Relaxed MHD (MRxMHD) with
   sub-Alfvénic field-aligned plasma flow $M_i^2 < 1$ (Qu et al., 2020/2021), proving exact
   vanishing of the interior Lorentz/Lamb triad for collinear Beltrami fields, the generalized
   Flow-MRxMHD Bernoulli interface jump law $\llbracket p + \frac{1}{2}(1 + M^2) B^2 \rrbracket = 0$
   with exact static Taylor-Hudson reduction at $M = 0$, and sub-Alfvénic PDE ellipticity paired
   with KAM Diophantine interface non-resonance.

10. **Kuramoto–Sakaguchi `K = V` Frustration Identity (`kuramoto_kv_frustration_shift`,
    `arXiv:2606.11585`, `arXiv:2606.18694`)**:
    Exact trigonometric continuation coupling identity via `Real.sin_add`, symmetric/antisymmetric
    torque decomposition under swap, and coherence energy symmetry/antisymmetry under phase lag $\delta$.

11. **Petri-Net Incidence Kernel P/T-Invariant Orthogonality (`petri_invariant_orthogonality`,
    `arXiv:2610.29725`)**:
    Exact algebraic proof that every conserved P-invariant $w \in \ker(B^\top)$ is orthogonal to
    every reachable transition displacement $B \sigma$ (preserving $\langle w, x \rangle$), and
    every cyclic T-invariant $\sigma \in \ker(B)$ yields zero net state displacement $x + B \sigma = x$.

12. **FPRM Contraction & Cauchy Halting Residual Bound (`fprm_contraction_cauchy_bound` &
    `fprm_shellDist_cauchy_halting`, `arXiv:2606.18206`)**:
    Exact geometric-series contraction and a posteriori fixed-point distance bound
    $\|z_{k+1} - z^\ast\| \le \frac{q}{1 - q}\|z_{k+1} - z_k\|$ for $0 \le q < 1$, instantiated on
    Euclidean shell space (`SlowFastTriadCascade` / `ZenoAmygdalaController`).

13. **Discrete Morse Strict Extremum Affine Scale Invariance (`morse_extremum_affine_invariance` &
    `morse_extremum_mad_zscore_invariance`)**:
    Proving $(v_t - v_{t-1})(v_t - v_{t+1}) > 0$ is strictly invariant under any positive affine
    transformation $a v + b$ ($a > 0$), grounding MAD z-score Morse gating.

14. **Drift-JEPA Spherical Tangent Recovery & Fork-JEPA Background Cancellation
    (`spherical_tangent_recovery_orthogonal`, `drift_recovery_step0_homotopy`,
    `fork_difference_cancels_shared_background`, `arXiv:2612.22331`)**:
    Proving exact tangent orthogonality $\langle v, d_{\mathrm{tan}} \rangle = 0$ of the spherical
    excess projection $d_{\mathrm{tan}} = d - \frac{\langle d, v \rangle}{\|v\|_2^2} v$,
    Step-0 homotopy $v + 0 \cdot d_{\mathrm{tan}} = v$ (including exact spherical retraction), and
    exact coordinatewise/vector cancellation of shared additive background confounds under
    cloned-state action forks $(f(s, a_1) + b(s)) - (f(s, a_2) + b(s)) = f(s, a_1) - f(s, a_2)$.

15. **DarkSnail v0.6.0 $S_{16}$ Role-Invariance & TTL-Gated Causal Subgoal Stack Termination
    (`colorPixels_perm_invariant`, `role_goal_distance_perm_invariant`,
    `role_goal_distance_2d_perm_invariant`, `extractRole_perm_equivariant`,
    `extractRole_is_unique_argmin`, `role_extracted_goal_distance_perm_invariant`,
    `causal_subgoal_stack_bounded_overhead`, `causal_subgoal_no_infinite_guided_loop`)**:
    Proving exact $S_{16}$ palette-permutation invariance of role-resolved goal distance
    functionals (`goalClearDist`, `goalMatchCountDist`, L1/Chebyshev `goalContactDist`) under
    palette bijection $\sigma \in S_{16}$ with role re-binding, exact $S_{16}$-equivariance and
    strict uniqueness of coordinate-order `(score, firstCoord)` role extraction (`extractRole`,
    composing end-to-end without pre-bound colors), and proving via the Lyapunov potential
    $\Phi_T(s) = \mathrm{remPushes}(s) \cdot T + \mathrm{activeTTL}(s)$ that any valid execution
    trace of a TTL-gated `CausalSubgoalStack` performs at most $K_{\max} \cdot T$ subgoal-guided
    steps before guaranteed permanent return to the terminal goal heuristic.

16. **DarkSnail v0.7.0 Finite Mirage Elimination under Empirical Sufficiency Falsification
    (`mirage_falsification_bounded_detours`, `mirage_falsification_eventual_valid_goal`)**:
    Over a finite predicate pool $P$ and finite latch-state space $Q$ partitioned into sufficient
    predicates $P^\ast \subseteq P$ and Level-1-necessary-only mirages $P \setminus P^\ast$,
    every reachable trace of empirical sufficiency falsification records only mirage pairs
    `s.falsified ⊆ (Finset.univ \ P_star) ×ˢ Finset.univ`, maintains `s.detours = s.falsified.card`,
    and incurs at most $|P \setminus P^\ast| \cdot |Q|$ terminal mirage detours; every infinite
    valid trace stabilizes in finite time while keeping every sufficient predicate $p \in P^\ast$
    strictly unfalsified across all latch states.

17. **DarkSnail v0.8.0 Greedy-Anchored Best-of-$K$ Sound Dominance & Playfield Subgrid
    Retrodiction Invariance (`greedy_anchored_best_of_k_sound_dominance`,
    `playfield_subgrid_retrodiction_invariance`)**:
    First, for first-verified non-falsified candidate selection `selectFirstVerified` over a
    greedy-anchored candidate list `h₀ :: rest` under any sound verifier (`ver h = true → h ∈ V_star`),
    proves zero false-positive inflation for all $K \ge 1$, exact preservation of every Rank-0
    greedy hit (zero dilution), exact `pass@K` coverage characterization, and monotonic `pass@K`
    coverage dominance. Second, for any playfield-scoped click operator `liftPlayfieldLaw P localRule`
    acting on coordinates inside $P$ and leaving $P^c$ untouched, proves exact pixel-for-pixel
    agreement on $P$ under any exogenous $P^c$ HUD/clock perturbation $\delta$, plus guaranteed
    `none` predictions outside the verified playfield $P$.
-/

@[expose] public section

namespace Ultrametric.Analysis.OcclusionTriad

open scoped BigOperators
open Real Finset

/-- Skew-symmetrized bilinear triad operator:
$$B_W(u, v)_k = \sum_{i, j \in \mathrm{Fin}\,C} u_i v_j (W_{i,j,k} - W_{i,k,j}).$$ -/
def triadOperator (C : ℕ) (W : Fin C → Fin C → Fin C → ℝ)
    (u v : Fin C → ℝ) (k : Fin C) : ℝ :=
  ∑ i : Fin C, ∑ j : Fin C, u i * v j * (W i j k - W i k j)

/-- Standard Euclidean inner product on $\mathbb{R}^M$. -/
def shellInner {M : ℕ} (x y : Fin M → ℝ) : ℝ :=
  ∑ k : Fin M, x k * y k

/-- Squared Euclidean norm $\|x\|_2^2 = \langle x, x \rangle$ on $\mathbb{R}^M$. -/
def shellEnergy {M : ℕ} (x : Fin M → ℝ) : ℝ :=
  shellInner x x

/-- Pointwise orthogonality $\langle v, B_W(u, v) \rangle = 0$. -/
theorem triad_pointwise_orthogonal {M : ℕ} (W : Fin M → Fin M → Fin M → ℝ)
    (u v : Fin M → ℝ) :
    shellInner v (triadOperator M W u v) = 0 := by
  unfold shellInner triadOperator
  simp_rw [mul_sum]; rw [sum_comm]
  refine sum_eq_zero fun i _ => ?_
  simp_rw [mul_sub, sum_sub_distrib, sub_eq_zero]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun k _ => by ring

/-- Skew-symmetrized color-occlusion interaction tensor
$$S(W, i, c_1, c_2) = W(i, c_1, c_2) - W(i, c_2, c_1)$$
representing the directed occlusion dominance of color $c_2$ over $c_1$ under structural mode $i$. -/
def skewTriad {C : ℕ} (W : Fin C → Fin C → Fin C → ℝ) (i c₁ c₂ : Fin C) : ℝ :=
  W i c₁ c₂ - W i c₂ c₁

/-! ### Theorem 1: Skew-Symmetric Color-Occlusion Antisymmetry -/

/-- **Theorem 1 (`skew_triad_swap_neg`)**:
For the skew-symmetrized color-occlusion interaction $S(W, i, c_1, c_2) = W(i, c_1, c_2) - W(i, c_2, c_1)$,
swapping $c_1 \leftrightarrow c_2$ negates the interaction:
$$S(W, i, c_2, c_1) = -S(W, i, c_1, c_2),$$
and self-interaction vanishes identically:
$$S(W, i, c_1, c_1) = 0.$$ -/
theorem skew_triad_swap_neg {C : ℕ} (W : Fin C → Fin C → Fin C → ℝ) (i c₁ c₂ : Fin C) :
    skewTriad W i c₂ c₁ = -skewTriad W i c₁ c₂ ∧ skewTriad W i c₁ c₁ = 0 := by
  unfold skewTriad; constructor <;> ring

/-- Self-occlusion interaction vanishes for any color $c$. -/
theorem skew_triad_self_zero {C : ℕ} (W : Fin C → Fin C → Fin C → ℝ) (i c : Fin C) :
    skewTriad W i c c = 0 :=
  (skew_triad_swap_neg W i c c).2

/-! ### Theorem 2: Exact Tie-Breaking of Symmetric 2-Color Collisions -/

/-- DarkSnail post-readout logit combining a symmetric/additive baseline logit $\ell_{\mathrm{sym}}$
with the skew-symmetric bilinear triad shift $B_W(u, v)$. -/
def postLogit (C : ℕ) (ℓ_sym : Fin C → ℝ) (W : Fin C → Fin C → Fin C → ℝ)
    (u v : Fin C → ℝ) (k : Fin C) : ℝ :=
  ℓ_sym k + triadOperator C W u v k

/-- Helper lemma: evaluation of `triadOperator` under a single active structural mode $u(i_0) = \beta$
and a 2-color collision state $v(c_1) = v(c_2) = \alpha$ (with $c_1 \neq c_2$). -/
lemma triadOperator_two_color_eval {C : ℕ} (W : Fin C → Fin C → Fin C → ℝ)
    (u v : Fin C → ℝ) (i₀ c₁ c₂ k : Fin C) (α β : ℝ)
    (hc : c₁ ≠ c₂)
    (hu_i0 : u i₀ = β)
    (hu_other : ∀ i : Fin C, i ≠ i₀ → u i = 0)
    (hv_c1 : v c₁ = α)
    (hv_c2 : v c₂ = α)
    (hv_other : ∀ c : Fin C, c ≠ c₁ → c ≠ c₂ → v c = 0) :
    triadOperator C W u v k =
      β * α * (W i₀ c₁ k - W i₀ k c₁) + β * α * (W i₀ c₂ k - W i₀ k c₂) := by
  unfold triadOperator
  rw [Finset.sum_eq_single i₀]
  · rw [← Finset.add_sum_erase _ _ (Finset.mem_univ c₁),
        ← Finset.add_sum_erase _ _ (Finset.mem_erase.mpr ⟨hc.symm, Finset.mem_univ c₂⟩),
        Finset.sum_eq_zero, add_zero, hu_i0, hv_c1, hv_c2]
    intro j hj
    simp only [Finset.mem_erase] at hj
    simp [hv_other j hj.2.1 hj.1]
  · exact fun i _ hi => Finset.sum_eq_zero fun j _ => by simp [hu_other i hi]
  · exact fun h => (h (Finset.mem_univ i₀)).elim

/-- **Theorem 2 (`occlusion_triad_breaks_symmetric_tie`)**:
Let $\ell_{\mathrm{sym}} : \mathrm{Fin}\,C \to \mathbb{R}$ be any symmetric/additive readout logit vector
that ties on two competing foreground colors $c_1, c_2$ ($\ell_{\mathrm{sym}}(c_1) = \ell_{\mathrm{sym}}(c_2)$).
In a 2-color collision state $v(c_1) = v(c_2) = \alpha > 0$ (and $v(c) = 0$ for $c \notin \{c_1, c_2\}$)
under a single structural mode $u(i_0) = \beta > 0$ (and $u(i) = 0$ for $i \neq i_0$), the DarkSnail
post-readout logit $\ell_{\mathrm{post}}(k) = \ell_{\mathrm{sym}}(k) + \mathrm{triadOperator}\,C\,W\,u\,v\,k$
satisfies:
$$\ell_{\mathrm{post}}(c_1) - \ell_{\mathrm{post}}(c_2) = 2 \cdot \beta \cdot \alpha \cdot (W(i_0, c_2, c_1) - W(i_0, c_1, c_2)),$$
and whenever $W(i_0, c_2, c_1) > W(i_0, c_1, c_2)$, we strictly have
$$\ell_{\mathrm{post}}(c_1) > \ell_{\mathrm{post}}(c_2).$$ -/
theorem occlusion_triad_breaks_symmetric_tie {C : ℕ}
    (ℓ_sym : Fin C → ℝ) (W : Fin C → Fin C → Fin C → ℝ)
    (u v : Fin C → ℝ) (i₀ c₁ c₂ : Fin C) (α β : ℝ)
    (hα : 0 < α) (hβ : 0 < β)
    (h_tie : ℓ_sym c₁ = ℓ_sym c₂)
    (hu_i0 : u i₀ = β)
    (hu_other : ∀ i : Fin C, i ≠ i₀ → u i = 0)
    (hv_c1 : v c₁ = α)
    (hv_c2 : v c₂ = α)
    (hv_other : ∀ c : Fin C, c ≠ c₁ → c ≠ c₂ → v c = 0) :
    (postLogit C ℓ_sym W u v c₁ - postLogit C ℓ_sym W u v c₂ =
      2 * β * α * (W i₀ c₂ c₁ - W i₀ c₁ c₂)) ∧
    (W i₀ c₂ c₁ > W i₀ c₁ c₂ →
      postLogit C ℓ_sym W u v c₁ > postLogit C ℓ_sym W u v c₂) := by
  have h_diff :
      postLogit C ℓ_sym W u v c₁ - postLogit C ℓ_sym W u v c₂ =
        2 * β * α * (W i₀ c₂ c₁ - W i₀ c₁ c₂) := by
    by_cases hc : c₁ = c₂
    · subst hc; ring
    · unfold postLogit
      rw [triadOperator_two_color_eval W u v i₀ c₁ c₂ c₁ α β hc hu_i0 hu_other hv_c1 hv_c2 hv_other,
          triadOperator_two_color_eval W u v i₀ c₁ c₂ c₂ α β hc hu_i0 hu_other hv_c1 hv_c2 hv_other,
          h_tie]
      ring
  exact ⟨h_diff, fun hW => by nlinarith [mul_pos hβ hα]⟩

/-! ### Theorem 3: DarkSnail Readout & Recurrent Triad Energy Conservation -/

/-- **Theorem 3 (`darksnail_readout_energy_conservation`)**:
For any structural vector $u$, color state $v$, and triad tensor $W$, the inner product of $v$
with the DarkSnail triad logit shift vanishes identically:
$$\sum_{k \in \mathrm{Fin}\,C} v(k) \cdot (\mathrm{triadOperator}\,C\,W\,u\,v\,k) = 0,$$
and for the Slow-Fast ($z_H \to z_L$) recurrent terminal step
$\dot{z}_L = \mathrm{triadOperator}\,M\,W_{\mathrm{rec}}\,z_H\,z_L$, the radial energy growth rate
$\langle z_L, \dot{z}_L \rangle$ vanishes identically. -/
theorem darksnail_readout_energy_conservation {C M : ℕ}
    (W : Fin C → Fin C → Fin C → ℝ) (u v : Fin C → ℝ)
    (W_rec : Fin M → Fin M → Fin M → ℝ) (z_H z_L : Fin M → ℝ) :
    (∑ k : Fin C, v k * triadOperator C W u v k) = 0 ∧
    shellInner z_L (triadOperator M W_rec z_H z_L) = 0 :=
  ⟨triad_pointwise_orthogonal W u v,
   triad_pointwise_orthogonal W_rec z_H z_L⟩

/-! ### Theorem 4: Step-0 System 1 Homotopy Equivalence -/

/-- Full DarkSnail readout combining pretrained System 1 logits $\ell_{\mathrm{S1}}$,
symmetric residual shift $\Delta_{\mathrm{sym}}$, and skew-symmetric triad readout shift. -/
def darksnailReadout (C : ℕ) (ℓ_S1 Δ_sym : Fin C → ℝ)
    (W : Fin C → Fin C → Fin C → ℝ) (u v : Fin C → ℝ) (k : Fin C) : ℝ :=
  ℓ_S1 k + Δ_sym k + triadOperator C W u v k

/-- **Theorem 4 (`darksnail_step0_system1_homotopy`)**:
At the Step-0 initialization $\Delta_{\mathrm{sym}} = 0$ and $W = 0$ (corresponding to $\delta z = 0$),
the DarkSnail readout equals the pretrained System 1 logit identically for all colors $k$:
$$\ell_{\mathrm{DS}}(\ell_{\mathrm{S1}}, 0, 0, u, v, k) = \ell_{\mathrm{S1}}(k).$$ -/
theorem darksnail_step0_system1_homotopy {C : ℕ}
    (ℓ_S1 u v : Fin C → ℝ) (k : Fin C) :
    darksnailReadout C ℓ_S1 0 0 u v k = ℓ_S1 k := by
  simp [darksnailReadout, triadOperator]

/-! ### Theorem 5: 2D Axial RoPE Medoid Invariance & Patch-Averaging Attenuation -/

/-- 2D rotation on $\mathbb{R} \times \mathbb{R}$ by angle $\theta$. -/
noncomputable def rot2 (θ : ℝ) (v : ℝ × ℝ) : ℝ × ℝ :=
  (Real.cos θ * v.1 - Real.sin θ * v.2, Real.sin θ * v.1 + Real.cos θ * v.2)

/-- Standard inner product on $\mathbb{R} \times \mathbb{R}$. -/
def inner2 (u v : ℝ × ℝ) : ℝ :=
  u.1 * v.1 + u.2 * v.2

/-- Squared Euclidean norm on $\mathbb{R} \times \mathbb{R}$. -/
def normSq2 (v : ℝ × ℝ) : ℝ :=
  inner2 v v

/-- 2D axial RoPE embedding on $(\mathbb{R} \times \mathbb{R}) \times (\mathbb{R} \times \mathbb{R})$
applying vertical rotation $\theta_y$ to the $y$-slice and horizontal rotation $\theta_x$ to the $x$-slice. -/
noncomputable def rope2d (θ_y θ_x : ℝ) (q_y q_x : ℝ × ℝ) : (ℝ × ℝ) × (ℝ × ℝ) :=
  (rot2 θ_y q_y, rot2 θ_x q_x)

/-- 2D axial inner product summing the vertical and horizontal slice inner products. -/
def inner2d (u v : (ℝ × ℝ) × (ℝ × ℝ)) : ℝ :=
  inner2 u.1 v.1 + inner2 u.2 v.2

/-- Squared Euclidean norm on the 2D axial space $(\mathbb{R} \times \mathbb{R}) \times (\mathbb{R} \times \mathbb{R})$. -/
def normSq2d (v : (ℝ × ℝ) × (ℝ × ℝ)) : ℝ :=
  normSq2 v.1 + normSq2 v.2

/-- Arithmetic midpoint of two 2D vectors. -/
noncomputable def avg2 (u v : ℝ × ℝ) : ℝ × ℝ :=
  ((u.1 + v.1) / 2, (u.2 + v.2) / 2)

/-- 2D arithmetic patch average of a key $(k_y, k_x)$ across two 2D grid phases $(\theta_{y,1}, \theta_{x,1})$
and $(\theta_{y,2}, \theta_{x,2})$. -/
noncomputable def rope2dPatchAvg (θ_y1 θ_x1 θ_y2 θ_x2 : ℝ) (k_y k_x : ℝ × ℝ) : (ℝ × ℝ) × (ℝ × ℝ) :=
  (avg2 (rot2 θ_y1 k_y) (rot2 θ_y2 k_y), avg2 (rot2 θ_x1 k_x) (rot2 θ_x2 k_x))

/-- Single-axis rotational shift invariance for `rot2` and `inner2`. -/
lemma inner2_rot2_shift (α β : ℝ) (u v : ℝ × ℝ) :
    inner2 (rot2 α u) (rot2 β v) = inner2 u (rot2 (β - α) v) := by
  unfold inner2 rot2; rw [Real.cos_sub, Real.sin_sub]; ring

/-- **Theorem 5a (`rope2d_medoid_relative_invariance`)**:
For any query at 2D angular coordinate $(y_q, x_q)$ and 2D medoid key at coordinate $(y^*, x^*)$,
the 2D axial rotary inner product is invariant under global grid translation and depends purely on
the relative 2D displacement $(y^* - y_q, x^* - x_q)$:
$$\langle \mathrm{rope2d}(y_q, x_q, q_y, q_x), \mathrm{rope2d}(y^*, x^*, k_y, k_x) \rangle
  = \langle q_y, \mathcal{R}_{y^* - y_q} k_y \rangle + \langle q_x, \mathcal{R}_{x^* - x_q} k_x \rangle.$$ -/
theorem rope2d_medoid_relative_invariance
    (y_q x_q y_star x_star : ℝ) (q_y q_x k_y k_x : ℝ × ℝ) :
    inner2d (rope2d y_q x_q q_y q_x) (rope2d y_star x_star k_y k_x) =
      inner2 q_y (rot2 (y_star - y_q) k_y) + inner2 q_x (rot2 (x_star - x_q) k_x) := by
  unfold inner2d rope2d; rw [inner2_rot2_shift, inner2_rot2_shift]

/-- Exact squared norm identity for the 2-point arithmetic average of rotated 2D vectors:
$$\left\|\frac{\mathcal{R}_{\theta_1} k + \mathcal{R}_{\theta_2} k}{2}\right\|^2
  = \|k\|^2 \cdot \frac{1 + \cos(\theta_1 - \theta_2)}{2}.$$ -/
lemma normSq2_avg2_rot2 (θ₁ θ₂ : ℝ) (k : ℝ × ℝ) :
    normSq2 (avg2 (rot2 θ₁ k) (rot2 θ₂ k)) =
      normSq2 k * (1 + Real.cos (θ₁ - θ₂)) / 2 := by
  unfold normSq2 inner2 avg2 rot2
  rw [Real.cos_sub]
  linear_combination
    ((k.1 ^ 2 + k.2 ^ 2) / 4) * Real.cos_sq_add_sin_sq θ₁ +
    ((k.1 ^ 2 + k.2 ^ 2) / 4) * Real.cos_sq_add_sin_sq θ₂

/-- Non-negativity of `normSq2`. -/
lemma normSq2_nonneg (k : ℝ × ℝ) : 0 ≤ normSq2 k :=
  add_nonneg (mul_self_nonneg k.1) (mul_self_nonneg k.2)

/-- Non-expansion of single-axis arithmetic average squared norm. -/
lemma normSq2_avg2_rot2_le (θ₁ θ₂ : ℝ) (k : ℝ × ℝ) :
    normSq2 (avg2 (rot2 θ₁ k) (rot2 θ₂ k)) ≤ normSq2 k := by
  rw [normSq2_avg2_rot2]
  nlinarith [Real.cos_le_one (θ₁ - θ₂), normSq2_nonneg k]

/-- Strict attenuation of single-axis arithmetic average squared norm when $\cos(\theta_1 - \theta_2) < 1$
and $\|k\|^2 > 0$. -/
lemma normSq2_avg2_rot2_lt (θ₁ θ₂ : ℝ) (k : ℝ × ℝ)
    (hcos : Real.cos (θ₁ - θ₂) < 1) (hk : 0 < normSq2 k) :
    normSq2 (avg2 (rot2 θ₁ k) (rot2 θ₂ k)) < normSq2 k := by
  rw [normSq2_avg2_rot2]; nlinarith

/-- **Theorem 5b (`rope2d_arithmetic_norm_lt`)**:
Whenever either the vertical phase difference satisfies $\cos(\theta_{y,1} - \theta_{y,2}) < 1$ with
$\|k_y\|^2 > 0$, or the horizontal phase difference satisfies $\cos(\theta_{x,1} - \theta_{x,2}) < 1$
with $\|k_x\|^2 > 0$, 2D arithmetic patch averaging strictly attenuates the squared 2D key norm:
$$\|\mathrm{rope2dPatchAvg}(\theta_{y,1}, \theta_{x,1}, \theta_{y,2}, \theta_{x,2}, k_y, k_x)\|^2
  < \|(k_y, k_x)\|^2.$$ -/
theorem rope2d_arithmetic_norm_lt
    (θ_y1 θ_x1 θ_y2 θ_x2 : ℝ) (k_y k_x : ℝ × ℝ)
    (h_att : (Real.cos (θ_y1 - θ_y2) < 1 ∧ 0 < normSq2 k_y) ∨
             (Real.cos (θ_x1 - θ_x2) < 1 ∧ 0 < normSq2 k_x)) :
    normSq2d (rope2dPatchAvg θ_y1 θ_x1 θ_y2 θ_x2 k_y k_x) < normSq2d (k_y, k_x) := by
  unfold normSq2d rope2dPatchAvg
  rcases h_att with ⟨hcy, hky⟩ | ⟨hcx, hkx⟩
  · linarith [normSq2_avg2_rot2_lt θ_y1 θ_y2 k_y hcy hky, normSq2_avg2_rot2_le θ_x1 θ_x2 k_x]
  · linarith [normSq2_avg2_rot2_le θ_y1 θ_y2 k_y, normSq2_avg2_rot2_lt θ_x1 θ_x2 k_x hcx hkx]

/-! ### Theorem 6: Multi-Step Unrolled Slow-Fast Spherical Invariance & Step-0 Homotopy -/

/-- Scaled tangent triad step $\delta v_k = \gamma \cdot B_{W_{\mathrm{rec}}}(u, v)_k$. -/
def tangentTriadStep (M : ℕ) (γ : ℝ) (W_rec : Fin M → Fin M → Fin M → ℝ)
    (u v : Fin M → ℝ) (k : Fin M) : ℝ :=
  γ * triadOperator M W_rec u v k

/-- Spherical norm retraction $\tilde{v}_k = \frac{\|v\|_2}{\|v_{\mathrm{upd}}\|_2} v_{\mathrm{upd}, k}$. -/
noncomputable def sphericalRetract {M : ℕ} (v v_upd : Fin M → ℝ) (k : Fin M) : ℝ :=
  (Real.sqrt (shellEnergy v) /
   Real.sqrt (shellEnergy v_upd)) * v_upd k

/-- Single-step tangent triad update followed by spherical norm retraction:
$$\tilde{v}_L = \frac{\|v_L\|_2}{\|v_L + \delta v_L\|_2} (v_L + \delta v_L), \qquad
  \delta v_L = \gamma B_{W_{\mathrm{rec}}}(u, v_L).$$ -/
noncomputable def sphericalTriadStep (M : ℕ) (γ : ℝ) (W_rec : Fin M → Fin M → Fin M → ℝ)
    (u v : Fin M → ℝ) : Fin M → ℝ :=
  let δv := tangentTriadStep M γ W_rec u v
  sphericalRetract v (fun k => v k + δv k)

/-- $T$-step unrolled Slow-Fast spherical triad trajectory $\tilde{v}_L^{(t)}$. -/
noncomputable def multistepSphericalTriad (M : ℕ) (γ : ℕ → ℝ)
    (W_rec : ℕ → Fin M → Fin M → Fin M → ℝ)
    (u : ℕ → Fin M → ℝ) (v₀ : Fin M → ℝ) : ℕ → (Fin M → ℝ)
  | 0 => v₀
  | t + 1 =>
      let v_t := multistepSphericalTriad M γ W_rec u v₀ t
      sphericalTriadStep M (γ t) (W_rec t) (u t) v_t

/-- Non-negativity of `shellEnergy`. -/
lemma shellEnergy_nonneg {M : ℕ} (x : Fin M → ℝ) :
    0 ≤ shellEnergy x := by
  unfold shellEnergy shellInner
  exact Finset.sum_nonneg fun k _ => mul_self_nonneg (x k)

/-- `shellEnergy x = 0` if and only if $x$ vanishes pointwise. -/
lemma shellEnergy_eq_zero_iff {M : ℕ} (x : Fin M → ℝ) :
    shellEnergy x = 0 ↔ ∀ k : Fin M, x k = 0 := by
  unfold shellEnergy shellInner
  simp [Finset.sum_eq_zero_iff_of_nonneg (fun k _ => mul_self_nonneg (x k))]

/-- Pointwise orthogonality $\langle v, \delta v \rangle = 0$ for the scaled tangent triad step. -/
lemma tangentTriadStep_orthogonal {M : ℕ} (γ : ℝ) (W_rec : Fin M → Fin M → Fin M → ℝ)
    (u v : Fin M → ℝ) :
    shellInner v (tangentTriadStep M γ W_rec u v) = 0 := by
  calc shellInner v (tangentTriadStep M γ W_rec u v)
    _ = γ * shellInner v (triadOperator M W_rec u v) := by
        unfold shellInner tangentTriadStep triadOperator
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun k _ => by ring
    _ = 0 := by rw [triad_pointwise_orthogonal, mul_zero]

/-- Discrete-time Pythagorean identity under orthogonal tangent updates $\langle v, \delta v \rangle = 0$. -/
lemma shellEnergy_add_of_orthogonal {M : ℕ} (v δv : Fin M → ℝ)
    (h_orth : shellInner v δv = 0) :
    shellEnergy (fun k => v k + δv k) =
      shellEnergy v + shellEnergy δv := by
  have h_expand :
      shellEnergy (fun k => v k + δv k) =
        shellEnergy v +
        2 * shellInner v δv +
        shellEnergy δv := by
    unfold shellEnergy shellInner
    simp only [← Finset.sum_add_distrib, Finset.mul_sum]
    exact Finset.sum_congr rfl fun k _ => by ring
  linarith

/-- Quadratic homogeneity of `shellEnergy` under scalar multiplication. -/
lemma shellEnergy_scale {M : ℕ} (c : ℝ) (x : Fin M → ℝ) :
    shellEnergy (fun k => c * x k) =
      c ^ 2 * shellEnergy x := by
  unfold shellEnergy shellInner
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun k _ => by ring

/-- Single-step spherical triad update preserves exact shell energy $\|\tilde{v}\|_2^2 = \|v\|_2^2$. -/
lemma sphericalTriadStep_preserves_energy {M : ℕ} (γ : ℝ)
    (W_rec : Fin M → Fin M → Fin M → ℝ) (u v : Fin M → ℝ) :
    shellEnergy (sphericalTriadStep M γ W_rec u v) =
      shellEnergy v := by
  unfold sphericalTriadStep sphericalRetract
  dsimp only
  rw [shellEnergy_scale]
  by_cases hv0 : shellEnergy v = 0
  · simp [hv0]
  · have hv_nonneg := shellEnergy_nonneg v
    have h_pyth := shellEnergy_add_of_orthogonal v _ (tangentTriadStep_orthogonal γ W_rec u v)
    have h_upd_pos :
        0 < shellEnergy (fun k => v k + tangentTriadStep M γ W_rec u v k) := by
      linarith [lt_of_le_of_ne hv_nonneg (Ne.symm hv0),
                shellEnergy_nonneg (tangentTriadStep M γ W_rec u v)]
    rw [div_pow, Real.sq_sqrt hv_nonneg, Real.sq_sqrt (le_of_lt h_upd_pos),
        div_mul_cancel₀ _ (ne_of_gt h_upd_pos)]

/-- **Theorem 6a (`darksnail_multistep_spherical_invariance`)**:
Across any $T$-step unrolled Slow-Fast spherical triad cascade $(v_L^{(t)})_{t=0}^T$,
the terminal retracted state preserves the exact initial squared Euclidean norm
$\|\tilde{v}_L^{(T)}\|_2^2 = \|v_L^{(0)}\|_2^2$, and at every intermediate step $t$,
the tangent triad perturbation $\delta v_L^{(t)}$ is strictly orthogonal to $v_L^{(t)}$:
$\langle v_L^{(t)}, \delta v_L^{(t)} \rangle = 0$. -/
theorem darksnail_multistep_spherical_invariance {M : ℕ}
    (γ : ℕ → ℝ) (W_rec : ℕ → Fin M → Fin M → Fin M → ℝ)
    (u : ℕ → Fin M → ℝ) (v₀ : Fin M → ℝ) (T : ℕ) :
    shellEnergy (multistepSphericalTriad M γ W_rec u v₀ T) =
      shellEnergy v₀ ∧
    (∀ t : ℕ,
      let v_t := multistepSphericalTriad M γ W_rec u v₀ t
      let δv_t := tangentTriadStep M (γ t) (W_rec t) (u t) v_t
      shellInner v_t δv_t = 0) := by
  refine ⟨?_, fun t => tangentTriadStep_orthogonal (γ t) (W_rec t) (u t) _⟩
  induction T with
  | zero => rfl
  | succ t ih => simp [multistepSphericalTriad, sphericalTriadStep_preserves_energy, ih]

/-- At $W_{\mathrm{rec}} = 0$, the single-step spherical triad update reduces to the identity. -/
lemma sphericalTriadStep_zero {M : ℕ} (γ : ℝ) (u v : Fin M → ℝ) :
    sphericalTriadStep M γ 0 u v = v := by
  funext k
  have h_tan : (fun i => v i + tangentTriadStep M γ 0 u v i) = v := by
    funext i; simp [tangentTriadStep, triadOperator]
  unfold sphericalTriadStep sphericalRetract
  dsimp only
  rw [h_tan, congr_fun h_tan k]
  by_cases hv0 : shellEnergy v = 0
  · simp [hv0, (shellEnergy_eq_zero_iff v).mp hv0 k]
  · have hv_pos := lt_of_le_of_ne (shellEnergy_nonneg v) (Ne.symm hv0)
    rw [div_self (ne_of_gt (Real.sqrt_pos.mpr hv_pos)), one_mul]

/-- Unmodified System 1 recurrent carry trajectory $(z_H^{(t)}, z_L^{(t)})_{t=0}^T$. -/
def system1CarryTrajectory {M : ℕ}
    (step_S1 : ℕ → (Fin M → ℝ) × (Fin M → ℝ) → (Fin M → ℝ) × (Fin M → ℝ))
    (z₀ : (Fin M → ℝ) × (Fin M → ℝ)) : ℕ → (Fin M → ℝ) × (Fin M → ℝ)
  | 0 => z₀
  | t + 1 => step_S1 t (system1CarryTrajectory step_S1 z₀ t)

/-- DarkSnail $T$-step unrolled Slow-Fast recurrent carry trajectory coupling
$z_H^{(t)} \to z_L^{(t)}$ via `sphericalTriadStep` and latent perturbation $(\delta z_H^{(t)}, \delta z_L^{(t)})$. -/
noncomputable def darksnailCarryTrajectory {M : ℕ}
    (step_S1 : ℕ → (Fin M → ℝ) × (Fin M → ℝ) → (Fin M → ℝ) × (Fin M → ℝ))
    (γ : ℕ → ℝ) (W_rec : ℕ → Fin M → Fin M → Fin M → ℝ)
    (δz_H δz_L : ℕ → Fin M → ℝ)
    (z₀ : (Fin M → ℝ) × (Fin M → ℝ)) : ℕ → (Fin M → ℝ) × (Fin M → ℝ)
  | 0 => z₀
  | t + 1 =>
      let z_t := darksnailCarryTrajectory step_S1 γ W_rec δz_H δz_L z₀ t
      let v_tilde := sphericalTriadStep M (γ t) (W_rec t) z_t.1 z_t.2
      step_S1 t (fun k => z_t.1 k + δz_H t k, fun k => v_tilde k + δz_L t k)

/-- **Theorem 6b (`darksnail_multistep_step0_homotopy`)**:
At the Step-0 initialization $W_{\mathrm{rec}} = 0$ and $\delta z = (0, 0)$, the $T$-step unrolled
spherical shell trajectory remains stationary at $v_0$, and the full $T$-step unrolled DarkSnail
recurrent carry trajectory reduces identically to the unmodified System 1 recurrent carry
trajectory $(z_H^{(t)}, z_L^{(t)})_{t=0}^T$ for all $T \in \mathbb{N}$. -/
theorem darksnail_multistep_step0_homotopy {M : ℕ}
    (step_S1 : ℕ → (Fin M → ℝ) × (Fin M → ℝ) → (Fin M → ℝ) × (Fin M → ℝ))
    (γ : ℕ → ℝ) (u : ℕ → Fin M → ℝ) (v₀ : Fin M → ℝ)
    (z₀ : (Fin M → ℝ) × (Fin M → ℝ)) (T : ℕ) :
    multistepSphericalTriad M γ 0 u v₀ T = v₀ ∧
    darksnailCarryTrajectory step_S1 γ 0 0 0 z₀ T =
      system1CarryTrajectory step_S1 z₀ T := by
  constructor <;> induction T with
  | zero => rfl
  | succ t ih =>
    simp [multistepSphericalTriad, darksnailCarryTrajectory, system1CarryTrajectory,
          ih, sphericalTriadStep_zero]

/-! ### Theorem 7 (Family 2.7): SO(6) Kelvin-Mandel Stiffness Rotor Conservation & Caliper Morse Shielding -/

/-- 6D Kelvin-Mandel quadratic elastic strain energy form
$$E_C(\varepsilon) = \varepsilon^\top C \varepsilon = \sum_{i, j \in \mathrm{Fin}\,6} \varepsilon_i C_{i,j} \varepsilon_j$$
(`g3vm/anisotropy.py`). -/
def elasticEnergy6 (C : Fin 6 → Fin 6 → ℝ) (ε : Fin 6 → ℝ) : ℝ :=
  ∑ i : Fin 6, ∑ j : Fin 6, ε i * C i j * ε j

/-- $6 \times 6$ matrix-vector product $(M x)_i = \sum_{j \in \mathrm{Fin}\,6} M_{i,j} x_j$. -/
def matVec6 (M : Fin 6 → Fin 6 → ℝ) (x : Fin 6 → ℝ) (i : Fin 6) : ℝ :=
  ∑ j : Fin 6, M i j * x j

/-- $6 \times 6$ matrix transpose $(M^\top)_{i,j} = M_{j,i}$. -/
def matTranspose6 (M : Fin 6 → Fin 6 → ℝ) (i j : Fin 6) : ℝ :=
  M j i

/-- Rotated $6 \times 6$ Kelvin-Mandel stiffness tensor under a 6D rotor $M$:
$$(M C M^\top)_{i,j} = \sum_{k, l \in \mathrm{Fin}\,6} M_{i,k} C_{k,l} M_{j,l}.$$ -/
def rotateStiffness6 (M C : Fin 6 → Fin 6 → ℝ) (i j : Fin 6) : ℝ :=
  ∑ k : Fin 6, ∑ l : Fin 6, M i k * C k l * M j l

/-- Trace of a $6 \times 6$ Kelvin-Mandel stiffness tensor $\mathrm{Tr}(C) = \sum_{i \in \mathrm{Fin}\,6} C_{i,i}$. -/
def trace6 (C : Fin 6 → Fin 6 → ℝ) : ℝ :=
  ∑ i : Fin 6, C i i

/-- 6D norm-preserving orthogonality predicate on Kelvin-Mandel strain space:
$$\|M^\top x\|_2^2 = \|x\|_2^2 \quad \forall x \in \mathbb{R}^6.$$ -/
def IsOrthogonal6 (M : Fin 6 → Fin 6 → ℝ) : Prop :=
  ∀ x : Fin 6 → ℝ,
    shellEnergy (matVec6 (matTranspose6 M) x) =
      shellEnergy x

/-- Column-orthonormality predicate $M^\top M = I_6$ ($\sum_{i \in \mathrm{Fin}\,6} M_{i,k} M_{i,l} = \delta_{k,l}$)
for $6 \times 6$ Kelvin-Mandel stiffness rotors. -/
def IsColOrthonormal6 (M : Fin 6 → Fin 6 → ℝ) : Prop :=
  ∀ k l : Fin 6, (∑ i : Fin 6, M i k * M i l) = if k = l then 1 else 0

/-- Row-orthonormality predicate $M M^\top = I_6$ ($\sum_{k \in \mathrm{Fin}\,6} M_{i,k} M_{j,k} = \delta_{i,j}$)
for $6 \times 6$ Kelvin-Mandel stiffness rotors. -/
def IsRowOrthonormal6 (M : Fin 6 → Fin 6 → ℝ) : Prop :=
  ∀ i j : Fin 6, (∑ k : Fin 6, M i k * M j k) = if i = j then 1 else 0

/-- Any row-orthonormal $6 \times 6$ matrix $M$ ($M M^\top = I_6$) preserves the 6D Euclidean
strain norm (`IsOrthogonal6 M`). -/
lemma isOrthogonal6_of_rowOrthonormal6 (M : Fin 6 → Fin 6 → ℝ)
    (hM : IsRowOrthonormal6 M) :
    IsOrthogonal6 M := by
  intro x
  unfold shellEnergy shellInner matVec6 matTranspose6
  calc (∑ k : Fin 6, (∑ i : Fin 6, M i k * x i) * (∑ j : Fin 6, M j k * x j))
    _ = ∑ i : Fin 6, ∑ j : Fin 6, x i * x j * (∑ k : Fin 6, M i k * M j k) := by
        simp only [Fin.sum_univ_six]; ring
    _ = ∑ k : Fin 6, x k * x k := by simp [hM _ _]

/-- Explicit planar bedding-dip Kelvin-Mandel stiffness rotor $M(R_y(\theta)) : \mathrm{Fin}\,6 \to \mathrm{Fin}\,6 \to \mathbb{R}$
for a dip tilt by angle $\theta$ in the $(x_1, x_3)$ plane (`build_kelvin_mandel_so6_rotor` in `g3vm/anisotropy.py`). -/
noncomputable def kelvinMandelDipRotor (θ : ℝ) (i j : Fin 6) : ℝ :=
  let c := Real.cos θ
  let s := Real.sin θ
  let s2 := Real.sqrt 2
  match i.val, j.val with
  | 0, 0 => c * c
  | 0, 2 => s * s
  | 0, 4 => s2 * c * s
  | 1, 1 => 1
  | 2, 0 => s * s
  | 2, 2 => c * c
  | 2, 4 => -s2 * c * s
  | 3, 3 => c
  | 3, 5 => -s
  | 4, 0 => -s2 * c * s
  | 4, 2 => s2 * c * s
  | 4, 4 => c * c - s * s
  | 5, 3 => s
  | 5, 5 => c
  | _, _ => 0

/-- At zero bedding dip ($\theta = 0$), the planar Kelvin-Mandel dip rotor reduces to the $6 \times 6$ identity matrix. -/
lemma kelvinMandelDipRotor_zero (i j : Fin 6) :
    kelvinMandelDipRotor 0 i j = if i = j then 1 else 0 := by
  fin_cases i <;> fin_cases j <;> simp [kelvinMandelDipRotor]

/-- For every bedding dip angle $\theta \in \mathbb{R}$, the planar Kelvin-Mandel dip rotor
`kelvinMandelDipRotor θ` is row-orthonormal ($M M^\top = I_6$), column-orthonormal
($M^\top M = I_6$), and orthogonal (`IsOrthogonal6`). -/
lemma kelvinMandelDipRotor_orthonormal (θ : ℝ) :
    IsRowOrthonormal6 (kelvinMandelDipRotor θ) ∧
    IsColOrthonormal6 (kelvinMandelDipRotor θ) ∧
    IsOrthogonal6 (kelvinMandelDipRotor θ) := by
  have h_row : ∀ φ : ℝ, IsRowOrthonormal6 (kelvinMandelDipRotor φ) := by
    intro φ a b
    have hs2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
    have h2 := Real.cos_sq_add_sin_sq φ
    have h4 : Real.cos φ ^ 4 + Real.sin φ ^ 4 = 1 - 2 * Real.cos φ ^ 2 * Real.sin φ ^ 2 := by
      linear_combination (Real.cos φ ^ 2 + Real.sin φ ^ 2 + 1) * h2
    rw [Fin.sum_univ_six]
    fin_cases a <;>
      simp only [kelvinMandelDipRotor, Fin.isValue, Fin.coe_ofNat_eq_mod, Nat.zero_mod,
        Nat.one_mod, Nat.reduceMod, Nat.mod_succ, zero_mul, add_zero, zero_add] <;>
      fin_cases b <;>
      simp only [mul_zero, add_zero, Fin.mk.injEq, Nat.reduceEqDiff, ↓reduceIte] <;>
      ring_nf <;> (try simp only [hs2]) <;> linarith [h2, h4]
  have h_tr : ∀ a b : Fin 6, kelvinMandelDipRotor θ a b = kelvinMandelDipRotor (-θ) b a := by
    intro a b; fin_cases a <;> fin_cases b <;> simp [kelvinMandelDipRotor]
  exact ⟨h_row θ, fun k l => by simpa only [h_tr] using h_row (-θ) k l,
    isOrthogonal6_of_rowOrthonormal6 _ (h_row θ)⟩

/-- **Theorem 7a (`elasticEnergy6_rotateStiffness6`)**:
For any $6 \times 6$ matrices $M, C$ and strain vector $\varepsilon : \mathrm{Fin}\,6 \to \mathbb{R}$,
the elastic strain energy of the rotated stiffness tensor `rotateStiffness6 M C` equals the elastic
strain energy of $C$ evaluated at the counter-rotated strain `matVec6 (matTranspose6 M) ε`:
$$\varepsilon^\top (M C M^\top) \varepsilon = (M^\top \varepsilon)^\top C (M^\top \varepsilon).$$ -/
theorem elasticEnergy6_rotateStiffness6 (M C : Fin 6 → Fin 6 → ℝ) (ε : Fin 6 → ℝ) :
    elasticEnergy6 (rotateStiffness6 M C) ε =
      elasticEnergy6 C (matVec6 (matTranspose6 M) ε) := by
  simp only [elasticEnergy6, rotateStiffness6, matVec6, matTranspose6, Fin.sum_univ_six]; ring

/-- **Theorem 7b (`so6_stiffness_preserves_pos_def`)**:
If $M$ satisfies `IsOrthogonal6 M` and $C$ is coercive (strictly positive-definite) with modulus
$\mu_{\min} > 0$, then the rotated TTI stiffness tensor `rotateStiffness6 M C` preserves the
exact coercivity lower bound:
$$\forall \varepsilon \in \mathbb{R}^6, \quad \mu_{\min} \|\varepsilon\|_2^2 \le \varepsilon^\top (M C M^\top) \varepsilon,$$
and for any non-zero strain ($\exists i, \varepsilon_i \neq 0$), we strictly have
$$0 < \varepsilon^\top (M C M^\top) \varepsilon.$$ -/
theorem so6_stiffness_preserves_pos_def (M C : Fin 6 → Fin 6 → ℝ) (μ_min : ℝ)
    (hM : IsOrthogonal6 M)
    (hμ : 0 < μ_min)
    (h_coercive : ∀ ξ : Fin 6 → ℝ,
      μ_min * shellEnergy ξ ≤ elasticEnergy6 C ξ) :
    (∀ ε : Fin 6 → ℝ,
      μ_min * shellEnergy ε ≤
        elasticEnergy6 (rotateStiffness6 M C) ε) ∧
    (∀ ε : Fin 6 → ℝ, (∃ i : Fin 6, ε i ≠ 0) →
      0 < elasticEnergy6 (rotateStiffness6 M C) ε) := by
  have h_bound : ∀ ε : Fin 6 → ℝ,
      μ_min * shellEnergy ε ≤
        elasticEnergy6 (rotateStiffness6 M C) ε := fun ε => by
    rw [elasticEnergy6_rotateStiffness6, ← hM ε]
    exact h_coercive _
  refine ⟨h_bound, fun ε ⟨i, hi⟩ => lt_of_lt_of_le (mul_pos hμ ?_) (h_bound ε)⟩
  exact lt_of_le_of_ne (shellEnergy_nonneg ε) fun h => hi ((shellEnergy_eq_zero_iff ε).mp h.symm i)

/-- **Theorem 7c (`so6_stiffness_trace_conservation`)**:
For any column-orthonormal $6 \times 6$ Kelvin-Mandel rotor $M$ ($\sum_i M_{i,k} M_{i,l} = \delta_{k,l}$)
and stiffness tensor $C$, rotating $C$ into tilted strata preserves its exact trace:
$$\mathrm{Tr}(M C M^\top) = \mathrm{Tr}(C).$$ -/
theorem so6_stiffness_trace_conservation (M C : Fin 6 → Fin 6 → ℝ)
    (hM : IsColOrthonormal6 M) :
    trace6 (rotateStiffness6 M C) = trace6 C := by
  unfold trace6 rotateStiffness6
  calc (∑ i : Fin 6, ∑ k : Fin 6, ∑ l : Fin 6, M i k * C k l * M i l)
    _ = ∑ k : Fin 6, ∑ l : Fin 6, C k l * (∑ i : Fin 6, M i k * M i l) := by
        simp only [Fin.sum_univ_six]; ring
    _ = ∑ i : Fin 6, C i i := by simp [hM _ _]

/-- 1D backward sonic difference $\Delta_- v(z) = v(z) - v(z - 1)$ along borehole depth $z \in \mathbb{Z}$
(`BeltramiWellLogShell` in `g3vm/engine.py`). -/
def deltaMinus (v : ℤ → ℝ) (z : ℤ) : ℝ :=
  v z - v (z - 1)

/-- 1D forward sonic difference $\Delta_+ v(z) = v(z) - v(z + 1)$ along borehole depth $z \in \mathbb{Z}$. -/
def deltaPlus (v : ℤ → ℝ) (z : ℤ) : ℝ :=
  v z - v (z + 1)

/-- 3-point discrete Morse critical-point impulse product
$$I_{\mathrm{Morse}}(v, z) = \Delta_- v(z) \cdot \Delta_+ v(z) = (v(z) - v(z - 1))(v(z) - v(z + 1)).$$ -/
def morseImpulseProd (v : ℤ → ℝ) (z : ℤ) : ℝ :=
  deltaMinus v z * deltaPlus v z

/-- Predicate characterizing a 3-point discrete Morse critical impulse ($I_{\mathrm{Morse}}(v, z) > 0$). -/
def isMorseImpulse (v : ℤ → ℝ) (z : ℤ) : Prop :=
  0 < morseImpulseProd v z

/-- 3-point discrete Laplacian spike amplitude estimator
$$\Delta_{3\mathrm{pt}} v(z) = \frac{\Delta_- v(z) + \Delta_+ v(z)}{2} = v(z) - \frac{v(z - 1) + v(z + 1)}{2}.$$ -/
noncomputable def laplacian3pt (v : ℤ → ℝ) (z : ℤ) : ℝ :=
  (deltaMinus v z + deltaPlus v z) / 2

/-- **Theorem 7d (`morseImpulse_iff_strict_extremum`)**:
The 3-point discrete Morse condition `isMorseImpulse v z` holds if and only if depth $z$ is either
a strict local sonic peak ($v(z - 1) < v(z)$ and $v(z + 1) < v(z)$) or a strict local sonic trough
($v(z) < v(z - 1)$ and $v(z) < v(z + 1)$). -/
theorem morseImpulse_iff_strict_extremum (v : ℤ → ℝ) (z : ℤ) :
    isMorseImpulse v z ↔
      (v (z - 1) < v z ∧ v (z + 1) < v z) ∨ (v z < v (z - 1) ∧ v z < v (z + 1)) := by
  unfold isMorseImpulse morseImpulseProd deltaMinus deltaPlus
  rw [mul_pos_iff]
  simp only [sub_pos, sub_neg]

/-- **Theorem 7e (`caliper_morse_rejects_washout_step`)**:
1. On any single-sided borehole caliper washout step where either flank is flat
   ($v(z) = v(z - 1)$ or $v(z) = v(z + 1)$), the Morse impulse product vanishes identically
   (`morseImpulseProd v z = 0`) and `¬ isMorseImpulse v z`.
2. On any monotone washout ramp or compaction trend
   ($v(z - 1) \le v(z) \le v(z + 1)$ or $v(z + 1) \le v(z) \le v(z - 1)$),
   the Morse impulse product is non-positive (`morseImpulseProd v z ≤ 0`) and `¬ isMorseImpulse v z`. -/
theorem caliper_morse_rejects_washout_step (v : ℤ → ℝ) (z : ℤ) :
    ((v z = v (z - 1) ∨ v z = v (z + 1)) →
      morseImpulseProd v z = 0 ∧ ¬ isMorseImpulse v z) ∧
    (((v (z - 1) ≤ v z ∧ v z ≤ v (z + 1)) ∨ (v (z + 1) ≤ v z ∧ v z ≤ v (z - 1))) →
      morseImpulseProd v z ≤ 0 ∧ ¬ isMorseImpulse v z) := by
  refine ⟨fun h_flat => ?_, fun h_mono => ?_⟩
  · have h0 : morseImpulseProd v z = 0 := by
      unfold morseImpulseProd deltaMinus deltaPlus
      rcases h_flat with h | h <;> { rw [h]; ring }
    exact ⟨h0, by unfold isMorseImpulse; linarith⟩
  · have h_le : morseImpulseProd v z ≤ 0 := by
      unfold morseImpulseProd deltaMinus deltaPlus
      rcases h_mono with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> nlinarith
    exact ⟨h_le, by unfold isMorseImpulse; linarith⟩

/-- **Theorem 7f (`caliper_morse_shields_thin_stringer`)**:
For any thin-bed carbonate, cryogenic water-ice, or high-Ti ilmenite stringer spike embedded in
background stratum velocity $v_{\mathrm{bg}}$ with $v(z - 1) = v_{\mathrm{bg}}$,
$v(z + 1) = v_{\mathrm{bg}}$, and $v(z) = v_{\mathrm{bg}} + \delta_{\mathrm{spike}}$
($\delta_{\mathrm{spike}} \neq 0$), the 3-point discrete Morse operator satisfies
`morseImpulseProd v z = δ_spike ^ 2`, strictly triggers `isMorseImpulse v z`, and recovers 100% of
the spike amplitude via `laplacian3pt v z = δ_spike`. -/
theorem caliper_morse_shields_thin_stringer (v : ℤ → ℝ) (z : ℤ) (v_bg δ_spike : ℝ)
    (h_left : v (z - 1) = v_bg)
    (h_right : v (z + 1) = v_bg)
    (h_center : v z = v_bg + δ_spike)
    (h_nz : δ_spike ≠ 0) :
    morseImpulseProd v z = δ_spike ^ 2 ∧
    isMorseImpulse v z ∧
    laplacian3pt v z = δ_spike := by
  have h_prod : morseImpulseProd v z = δ_spike ^ 2 := by
    unfold morseImpulseProd deltaMinus deltaPlus; rw [h_left, h_right, h_center]; ring
  refine ⟨h_prod, by unfold isMorseImpulse; rw [h_prod]; positivity, ?_⟩
  unfold laplacian3pt deltaMinus deltaPlus; rw [h_left, h_right, h_center]; ring

/-! ### Theorem 8 (Family 2.8): 3D Ideal MHD / Stellarator Symmetry-Breaking Isomorphism -/

/-- 3D vector cross product $(u \times v)_k$ on $\mathrm{Fin}\,3 \to \mathbb{R}$:
$$u \times v = (u_1 v_2 - u_2 v_1,\, u_2 v_0 - u_0 v_2,\, u_0 v_1 - u_1 v_0).$$ -/
def cross3 (u v : Fin 3 → ℝ) (k : Fin 3) : ℝ :=
  match k.val with
  | 0 => u 1 * v 2 - u 2 * v 1
  | 1 => u 2 * v 0 - u 0 * v 2
  | _ => u 0 * v 1 - u 1 * v 0

/-- 3D cyclic Levi-Civita generator tensor $W_{\mathrm{LC}} : \mathrm{Fin}\,3 \to \mathrm{Fin}\,3 \to \mathrm{Fin}\,3 \to \mathbb{R}$
taking value $1$ on even cyclic triples $(0, 1, 2), (1, 2, 0), (2, 0, 1)$ and $0$ otherwise, so that
its skew-symmetrization $W_{\mathrm{LC}}(i, j, k) - W_{\mathrm{LC}}(i, k, j) = \varepsilon_{ijk}$
is the exact 3D Levi-Civita antisymmetric symbol. -/
def leviCivitaHalfTensor (i j k : Fin 3) : ℝ :=
  match i.val, j.val, k.val with
  | 0, 1, 2 => 1
  | 1, 2, 0 => 1
  | 2, 0, 1 => 1
  | _, _, _ => 0

/-- **Theorem 8a (`cross3_eq_triadOperator`)**:
For all 3D vector fields $u, v : \mathrm{Fin}\,3 \to \mathbb{R}$ and component $k \in \mathrm{Fin}\,3$,
the $C = 3$ DarkSnail `triadOperator` with `leviCivitaHalfTensor` is identically the 3D cross product:
$$B_{W_{\mathrm{LC}}}(u, v)_k = (u \times v)_k.$$
In particular, both the 3D MHD Lorentz force $\mathbf{J} \times \mathbf{B}$ and the 3D hydrodynamic
Lamb vector $\boldsymbol{\omega} \times \mathbf{u}$ are exact $C = 3$ instances of `triadOperator`. -/
theorem cross3_eq_triadOperator (u v : Fin 3 → ℝ) (k : Fin 3) :
    triadOperator 3 leviCivitaHalfTensor u v k = cross3 u v k := by
  fin_cases k <;>
    simp [triadOperator, leviCivitaHalfTensor,
      cross3, Fin.sum_univ_three] <;>
    ring

/-- 3D ideal magnetohydrodynamic (MHD) static force-balance predicate
$$\mathbf{J} \times \mathbf{B} = \nabla p \iff \forall k \in \mathrm{Fin}\,3,\; B_{W_{\mathrm{LC}}}(\mathbf{J}, \mathbf{B})_k = (\nabla p)_k.$$ -/
def IsIdealMHDBalance (J B grad_p : Fin 3 → ℝ) : Prop :=
  ∀ k : Fin 3, triadOperator 3 leviCivitaHalfTensor J B k = grad_p k

/-- Steady 3D Euler / Beltrami hydrodynamic force-balance predicate
$$\boldsymbol{\omega} \times \mathbf{u} = -\nabla H \iff \forall k \in \mathrm{Fin}\,3,\; B_{W_{\mathrm{LC}}}(\boldsymbol{\omega}, \mathbf{u})_k = -(\nabla H)_k,$$
where $\boldsymbol{\omega} = \nabla \times \mathbf{u}$ is vorticity and $H = p + \frac{1}{2}|\mathbf{u}|^2$ is the Bernoulli head. -/
def IsEulerLambBalance (ω u grad_H : Fin 3 → ℝ) : Prop :=
  ∀ k : Fin 3, triadOperator 3 leviCivitaHalfTensor ω u k = -grad_H k

/-- Canonical involutive isomorphism mapping a 3D ideal MHD state $(\mathbf{J}, \mathbf{B}, \nabla p)$
to its dual steady Euler hydrodynamic state $(\boldsymbol{\omega}, \mathbf{u}, \nabla H) = (\mathbf{J}, \mathbf{B}, -\nabla p)$. -/
def mhdToEulerMap (state : (Fin 3 → ℝ) × (Fin 3 → ℝ) × (Fin 3 → ℝ)) :
    (Fin 3 → ℝ) × (Fin 3 → ℝ) × (Fin 3 → ℝ) :=
  (state.1, state.2.1, -state.2.2)

/-- `mhdToEulerMap` is a strict involution on 3D force-balance triples. -/
lemma mhdToEulerMap_involutive : Function.Involutive mhdToEulerMap := by
  rintro ⟨J, B, grad_p⟩; simp [mhdToEulerMap]

/-- **Theorem 8b (`mhd_euler_force_balance_bijection`)**:
1. The MHD-to-Euler state map `mhdToEulerMap` $(\mathbf{J}, \mathbf{B}, \nabla p) \mapsto (\mathbf{J}, \mathbf{B}, -\nabla p)$
   is a bijection and an exact involution (`mhdToEulerMap (mhdToEulerMap s) = s`).
2. A triple $(\mathbf{J}, \mathbf{B}, \nabla p)$ satisfies 3D ideal MHD force balance
   $\mathbf{J} \times \mathbf{B} = \nabla p$ if and only if its image under `mhdToEulerMap`
   satisfies steady Euler / Beltrami Lamb-vector balance $\boldsymbol{\omega} \times \mathbf{u} = -\nabla H$,
   which in turn holds if and only if `cross3 J B k = grad_p k` for all $k \in \mathrm{Fin}\,3$. -/
theorem mhd_euler_force_balance_bijection :
    Function.Bijective mhdToEulerMap ∧
    (∀ s : (Fin 3 → ℝ) × (Fin 3 → ℝ) × (Fin 3 → ℝ),
      mhdToEulerMap (mhdToEulerMap s) = s) ∧
    (∀ J B grad_p : Fin 3 → ℝ,
      IsIdealMHDBalance J B grad_p ↔
        IsEulerLambBalance (mhdToEulerMap (J, B, grad_p)).1
          (mhdToEulerMap (J, B, grad_p)).2.1
          (mhdToEulerMap (J, B, grad_p)).2.2) ∧
    (∀ J B grad_p : Fin 3 → ℝ,
      IsIdealMHDBalance J B grad_p ↔ (∀ k : Fin 3, cross3 J B k = grad_p k)) := by
  refine ⟨mhdToEulerMap_involutive.bijective, mhdToEulerMap_involutive,
    fun J B grad_p => by simp [IsIdealMHDBalance, IsEulerLambBalance, mhdToEulerMap],
    fun J B grad_p => by simp [IsIdealMHDBalance, cross3_eq_triadOperator]⟩

/-- Magnetic flux-surface tangency (confinement) predicate:
$$\mathbf{B} \cdot \nabla\psi = \langle \mathbf{B}, \nabla\psi \rangle = 0,$$
expressing that the magnetic field $\mathbf{B}$ lies everywhere tangent to constant-flux surfaces $\psi = \text{const}$. -/
def IsFluxSurfaceConfined {C : ℕ} (B grad_ψ : Fin C → ℝ) : Prop :=
  shellInner B grad_ψ = 0

/-- **Theorem 8c (`mhd_flux_surface_confinement_iff`)**:
1. Under the generalized MHD / stellarator force-balance relation $\nabla\psi = B_W(u, v)$
   (identifying active current $u \leftrightarrow \mathbf{J}$ and magnetic field $v \leftrightarrow \mathbf{B}$),
   tangent flux-surface confinement $\mathbf{B} \cdot \nabla\psi = 0$ is equivalent to triad orthogonality
   $\langle v, B_W(u, v) \rangle = 0$.
2. Both `IsFluxSurfaceConfined v (triadOperator C W u v)` in arbitrary mode dimension $C$ and
   3D magnetic Lorentz orthogonality $\mathbf{B} \cdot (\mathbf{J} \times \mathbf{B}) = 0$ hold
   identically for all interaction tensors $W$ and fields $u, v, \mathbf{J}, \mathbf{B}$. -/
theorem mhd_flux_surface_confinement_iff {C : ℕ}
    (W : Fin C → Fin C → Fin C → ℝ) (u v grad_ψ : Fin C → ℝ)
    (J B : Fin 3 → ℝ) :
    (grad_ψ = triadOperator C W u v →
      (IsFluxSurfaceConfined v grad_ψ ↔
        shellInner v (triadOperator C W u v) = 0)) ∧
    IsFluxSurfaceConfined v (triadOperator C W u v) ∧
    shellInner B (cross3 J B) = 0 := by
  refine ⟨fun h => h ▸ Iff.rfl, triad_pointwise_orthogonal W u v, ?_⟩
  rw [← funext (cross3_eq_triadOperator J B)]
  exact triad_pointwise_orthogonal leviCivitaHalfTensor J B

/-- Non-stellarator-symmetric (parity-odd $\sin(m\theta - n\zeta)$) triad perturbation shift
$$\delta z(\tau_0)_k = \tau_0 \cdot B_W(u, v)_k$$
scaled by the magnetic torsion / non-axisymmetric parity amplitude $\tau_0 \in \mathbb{R}$. -/
def stellaratorParityShift (C : ℕ) (τ₀ : ℝ) (W : Fin C → Fin C → Fin C → ℝ)
    (u v : Fin C → ℝ) (k : Fin C) : ℝ :=
  τ₀ * triadOperator C W u v k

/-- Full stellarator Fourier mode readout combining a stellarator-symmetric (parity-even
$\cos(m\theta - n\zeta)$) baseline $\ell_{\mathrm{sym}}$ with the skew-symmetric parity perturbation
`stellaratorParityShift`:
$$\ell_{\mathrm{stell}}(k) = \ell_{\mathrm{sym}}(k) + \tau_0 B_W(u, v)_k.$$ -/
def stellaratorReadout (C : ℕ) (ℓ_sym : Fin C → ℝ) (τ₀ : ℝ)
    (W : Fin C → Fin C → Fin C → ℝ) (u v : Fin C → ℝ) (k : Fin C) : ℝ :=
  ℓ_sym k + stellaratorParityShift C τ₀ W u v k

/-- **Theorem 8d (`stellarator_parity_breaks_tie_and_conserves_flux`)**:
Let $\ell_{\mathrm{sym}} : \mathrm{Fin}\,C \to \mathbb{R}$ be any stellarator-symmetric (parity-even)
baseline readout that ties on two resonant Fourier modes $c_1, c_2$
($\ell_{\mathrm{sym}}(c_1) = \ell_{\mathrm{sym}}(c_2)$). In a 2-mode resonant collision state
$v(c_1) = v(c_2) = \alpha > 0$ (and $v(c) = 0$ for $c \notin \{c_1, c_2\}$) driven by active current
mode $u(i_0) = \beta > 0$ (and $u(i) = 0$ for $i \neq i_0$) with non-stellarator-symmetric torsion
parameter $\tau_0 > 0$:
1. **Resonant Mode Tie-Breaking**:
   $$\ell_{\mathrm{stell}}(c_1) - \ell_{\mathrm{stell}}(c_2) = 2 \tau_0 \beta \alpha \bigl(W(i_0, c_2, c_1) - W(i_0, c_1, c_2)\bigr),$$
   and whenever $W(i_0, c_2, c_1) > W(i_0, c_1, c_2)$, we strictly have
   $\ell_{\mathrm{stell}}(c_1) > \ell_{\mathrm{stell}}(c_2)$.
2. **Tangent Flux-Surface Confinement**:
   The non-stellarator-symmetric perturbation $\delta z(\tau_0)$ remains strictly tangent to the
   magnetic flux surface (`IsFluxSurfaceConfined v (stellaratorParityShift C τ₀ W u v)`, i.e.,
   $\langle v, \delta z(\tau_0) \rangle = 0$). -/
theorem stellarator_parity_breaks_tie_and_conserves_flux {C : ℕ}
    (ℓ_sym : Fin C → ℝ) (τ₀ : ℝ) (W : Fin C → Fin C → Fin C → ℝ)
    (u v : Fin C → ℝ) (i₀ c₁ c₂ : Fin C) (α β : ℝ)
    (hτ : 0 < τ₀) (hα : 0 < α) (hβ : 0 < β)
    (h_tie : ℓ_sym c₁ = ℓ_sym c₂)
    (hu_i0 : u i₀ = β)
    (hu_other : ∀ i : Fin C, i ≠ i₀ → u i = 0)
    (hv_c1 : v c₁ = α)
    (hv_c2 : v c₂ = α)
    (hv_other : ∀ c : Fin C, c ≠ c₁ → c ≠ c₂ → v c = 0) :
    (stellaratorReadout C ℓ_sym τ₀ W u v c₁ -
      stellaratorReadout C ℓ_sym τ₀ W u v c₂ =
        2 * τ₀ * β * α * (W i₀ c₂ c₁ - W i₀ c₁ c₂)) ∧
    (W i₀ c₂ c₁ > W i₀ c₁ c₂ →
      stellaratorReadout C ℓ_sym τ₀ W u v c₁ >
        stellaratorReadout C ℓ_sym τ₀ W u v c₂) ∧
    IsFluxSurfaceConfined v (stellaratorParityShift C τ₀ W u v) := by
  have h_occl := (occlusion_triad_breaks_symmetric_tie ℓ_sym W u v i₀ c₁ c₂ α β
    hα hβ h_tie hu_i0 hu_other hv_c1 hv_c2 hv_other).1
  have h_diff : stellaratorReadout C ℓ_sym τ₀ W u v c₁ -
      stellaratorReadout C ℓ_sym τ₀ W u v c₂ = 2 * τ₀ * β * α * (W i₀ c₂ c₁ - W i₀ c₁ c₂) := by
    unfold stellaratorReadout stellaratorParityShift; unfold postLogit at h_occl
    linear_combination (1 - τ₀) * h_tie + τ₀ * h_occl
  exact ⟨h_diff, fun hW => by nlinarith [mul_pos (mul_pos hτ hβ) hα],
    tangentTriadStep_orthogonal τ₀ W u v⟩

/-- **Theorem 8e (`stellarator_zero_torsion_homotopy_iff`)**:
For any non-degenerate triad interaction (`∃ k : Fin C, triadOperator C W u v k ≠ 0`),
the non-stellarator-symmetric parity shift $\delta z(\tau_0) = \mathrm{stellaratorParityShift}\,C\,\tau_0\,W\,u\,v$
vanishes if and only if the magnetic torsion parameter vanishes ($\tau_0 = 0 \iff \delta z(\tau_0) = 0$),
and at $\tau_0 = 0$ the full stellarator readout reduces identically to the stellarator-symmetric
baseline $\ell_{\mathrm{sym}}$. -/
theorem stellarator_zero_torsion_homotopy_iff {C : ℕ}
    (ℓ_sym : Fin C → ℝ) (τ₀ : ℝ) (W : Fin C → Fin C → Fin C → ℝ)
    (u v : Fin C → ℝ)
    (h_nondeg : ∃ k : Fin C, triadOperator C W u v k ≠ 0) :
    (τ₀ = 0 ↔ stellaratorParityShift C τ₀ W u v = 0) ∧
    (τ₀ = 0 → ∀ k : Fin C, stellaratorReadout C ℓ_sym τ₀ W u v k = ℓ_sym k) := by
  rcases h_nondeg with ⟨k, hk⟩
  refine ⟨⟨fun hτ => funext fun i => by simp [stellaratorParityShift, hτ],
    fun h0 => (mul_eq_zero.mp (congr_fun h0 k)).resolve_right hk⟩,
    fun hτ i => by simp [stellaratorReadout, stellaratorParityShift, hτ]⟩

/-! ### Theorem 9 (Family 2.9): Relaxed-Flow MRxMHD Bernoulli Jump & Cross-Helicity Collinearity -/

/-- Effective Relaxed-Flow MRxMHD Beltrami multiplier
$$\tilde{\mu}_i = \frac{\mu_i}{1 - M_i^2}$$
for field-aligned sub-Alfvénic Mach number $M_i$ ($M_i^2 < 1$) from Qu, Dewar, Ebrahimi,
Anderson, Hudson & Hole (2020, arXiv:2001.06984). -/
noncomputable def flowBeltramiMultiplier (μ M : ℝ) : ℝ :=
  μ / (1 - M ^ 2)

/-- At zero Mach flow ($M = 0$), the effective flow-Beltrami multiplier reduces identically to
the static Taylor-Woltjer Beltrami multiplier $\mu$. -/
theorem sub_alfvenic_beltrami_homotopy_zero_flow (μ : ℝ) :
    flowBeltramiMultiplier μ 0 = μ := by
  unfold flowBeltramiMultiplier; ring

/-- In the sub-Alfvénic elliptic regime ($M^2 < 1$) with positive Beltrami parameter $\mu > 0$,
the effective Relaxed-Flow MRxMHD multiplier $\tilde{\mu} = \mu / (1 - M^2)$ is strictly positive. -/
theorem sub_alfvenic_beltrami_pos (μ M : ℝ) (hμ : 0 < μ) (hM : M ^ 2 < 1) :
    0 < flowBeltramiMultiplier μ M :=
  div_pos hμ (by linarith)

/-- Collinear Beltrami current/vorticity/flow field $u_k = \alpha B_k$ (representing either a
force-free Beltrami current $\mathbf{J} = \tilde{\mu} \mathbf{B}$ or a field-aligned Mach flow
$\mathbf{v} = M \mathbf{B}$). -/
def collinearBeltramiField (α : ℝ) (B : Fin 3 → ℝ) (k : Fin 3) : ℝ :=
  α * B k

/-- **Theorem 9a (`beltrami_cross_helicity_collinear_lorentz_vanishes`)**:
For any collinear Beltrami current, vorticity, or field-aligned Mach velocity field
$u = \alpha B$ ($\alpha \in \mathbb{R}$, $B : \mathrm{Fin}\,3 \to \mathbb{R}$), both the 3D
Levi-Civita `triadOperator` and the 3D vector cross product vanish identically across all
coordinates $k \in \mathrm{Fin}\,3$:
$$B_{W_{\mathrm{LC}}}(\alpha \mathbf{B}, \mathbf{B})_k = (\alpha \mathbf{B} \times \mathbf{B})_k = 0.$$
This guarantees exact force-free interior relaxation ($\mathbf{J}_i \times \mathbf{B}_i = \mathbf{0}$
and $\mathbf{v}_i \times \mathbf{B}_i = \mathbf{0}$) within each MRxMHD shell $\mathcal{V}_i$. -/
theorem beltrami_cross_helicity_collinear_lorentz_vanishes (α : ℝ) (B : Fin 3 → ℝ) (k : Fin 3) :
    triadOperator 3 leviCivitaHalfTensor (collinearBeltramiField α B) B k = 0 ∧
    cross3 (collinearBeltramiField α B) B k = 0 := by
  rw [cross3_eq_triadOperator, and_self_iff]
  fin_cases k <;> simp [cross3, collinearBeltramiField] <;> ring

/-- Generalized Relaxed-Flow MRxMHD Bernoulli pressure-plus-magnetic-plus-kinetic head:
$$H_{\mathrm{flow}}(p, B^2, M) = p + \frac{(1 + M^2) B^2}{2}.$$ -/
noncomputable def flowBernoulliHead (p B_sq M : ℝ) : ℝ :=
  p + (1 + M ^ 2) * B_sq / 2

/-- Interface jump balance predicate across a stepped-pressure MRxMHD transport barrier $\mathcal{I}_i$:
$$\llbracket p + \tfrac{1}{2}(1 + M^2) B^2 \rrbracket_{\mathcal{I}_i} = 0
\iff H_{\mathrm{flow}}(p_1, B_1^2, M_1) = H_{\mathrm{flow}}(p_2, B_2^2, M_2).$$ -/
def IsFlowMRxMHDJumpBalanced (p₁ B₁_sq M₁ p₂ B₂_sq M₂ : ℝ) : Prop :=
  flowBernoulliHead p₁ B₁_sq M₁ = flowBernoulliHead p₂ B₂_sq M₂

/-- **Theorem 9b (`mrxmhd_flow_bernoulli_jump_conservation`)**:
1. The generalized Flow-MRxMHD interface jump condition `IsFlowMRxMHDJumpBalanced p₁ B₁_sq M₁ p₂ B₂_sq M₂`
   holds if and only if the plasma pressure jump satisfies
   $$p_2 - p_1 = \frac{(1 + M_1^2) B_1^2 - (1 + M_2^2) B_2^2}{2}.$$
2. At zero Alfvénic Mach flow ($M_1 = 0, M_2 = 0$), the Flow-MRxMHD jump condition reduces
   identically to the static Taylor-Hudson MRxMHD pressure jump
   $$p_2 - p_1 = \frac{B_1^2 - B_2^2}{2}.$$ -/
theorem mrxmhd_flow_bernoulli_jump_conservation (p₁ B₁_sq M₁ p₂ B₂_sq M₂ : ℝ) :
    (IsFlowMRxMHDJumpBalanced p₁ B₁_sq M₁ p₂ B₂_sq M₂ ↔
      p₂ - p₁ = ((1 + M₁ ^ 2) * B₁_sq - (1 + M₂ ^ 2) * B₂_sq) / 2) ∧
    (IsFlowMRxMHDJumpBalanced p₁ B₁_sq 0 p₂ B₂_sq 0 ↔
      p₂ - p₁ = (B₁_sq - B₂_sq) / 2) := by
  unfold IsFlowMRxMHDJumpBalanced flowBernoulliHead
  refine ⟨⟨fun h => by linarith, fun h => by linarith⟩, ⟨fun h => ?_, fun h => ?_⟩⟩ <;>
    { ring_nf at h ⊢; linarith }

/-- KAM Diophantine non-resonance gap measuring the distance of interface rotational transform
$\iota$ from rational mode $(n, m)$:
$$\Delta_{\mathrm{KAM}}(\iota, n, m) = \left|\iota - \frac{n}{m}\right|.$$ -/
noncomputable def kamDiophantineGap (ι : ℝ) (n m : ℕ) : ℝ :=
  |ι - (n : ℝ) / (m : ℝ)|

/-- KAM interface admissibility predicate for stepped-pressure MRxMHD barriers with flow
(Qu, Hudson, Dewar, Loizu & Hole, 2021, arXiv:2108.02056), combining sub-Alfvénic PDE ellipticity
($M^2 < 1$) and the Diophantine non-resonance lower bound $\gamma / m^\nu \le |\iota - n/m|$. -/
def IsKAMInterfaceAdmissible (ι M γ ν : ℝ) (n m : ℕ) : Prop :=
  M ^ 2 < 1 ∧ γ / ((m : ℝ) ^ ν) ≤ kamDiophantineGap ι n m

/-- **Theorem 9c (`kam_sub_alfvenic_ellipticity_and_gap`)**:
Every KAM-admissible stepped-pressure interface (`IsKAMInterfaceAdmissible ι M γ ν n m`) strictly
preserves positive sub-Alfvénic Beltrami ellipticity ($0 < 1 - M^2$) and satisfies the Diophantine
non-resonance bound $\gamma / m^\nu \le |\iota - n / m|$. -/
theorem kam_sub_alfvenic_ellipticity_and_gap (ι M γ ν : ℝ) (n m : ℕ)
    (h : IsKAMInterfaceAdmissible ι M γ ν n m) :
    0 < 1 - M ^ 2 ∧ γ / ((m : ℝ) ^ ν) ≤ |ι - (n : ℝ) / (m : ℝ)| :=
  ⟨by linarith [h.1], h.2⟩

/-! ### Theorem 10: Kuramoto–Sakaguchi `K = V` Frustration Shift Identity -/

/-- Kuramoto–Sakaguchi frustrated pairwise coupling $\sin((\theta_u - \theta_t) + \delta)$
for `K = V` toroidal self-attention (`arXiv:2606.11585`, `arXiv:2606.18694`). -/
noncomputable def kuramotoFrustratedCoupling (θ_u θ_t δ : ℝ) : ℝ :=
  Real.sin ((θ_u - θ_t) + δ)

/-- Kuramoto–Sakaguchi pairwise coherence energy $\cos((\theta_u - \theta_t) + \delta)$. -/
noncomputable def kuramotoCoherenceEnergy (θ_u θ_t δ : ℝ) : ℝ :=
  Real.cos ((θ_u - θ_t) + δ)

/-- **Theorem 10 (`kuramoto_kv_frustration_shift`, `arXiv:2606.11585`, `arXiv:2606.18694`)**:
For oscillator phases $\theta_u, \theta_t \in \mathbb{R}$ and Kuramoto–Sakaguchi frustration
phase lag $\delta \in \mathbb{R}$:
1. **Exact continuation coupling identity**:
   $$\sin((\theta_u - \theta_t) + \delta) = \sin(\theta_u - \theta_t)\cos\delta + \cos(\theta_u - \theta_t)\sin\delta.$$
2. **Swap symmetry/antisymmetry decomposition**:
   - The symmetric sum equals $2\cos(\theta_u - \theta_t)\sin\delta$ (directed continuation drive).
   - The antisymmetric difference equals $2\sin(\theta_u - \theta_t)\cos\delta$ (synchronizing torque).
3. **Swap + lag-negation parity**:
   swapping $(\theta_u, \theta_t)$ while negating $\delta \mapsto -\delta$ strictly negates the
   frustrated coupling and preserves the coherence energy identically.
4. **Zero-frustration (`δ = 0`) reduction**:
   coupling is strictly antisymmetric and coherence energy is strictly symmetric. -/
theorem kuramoto_kv_frustration_shift (θ_u θ_t δ : ℝ) :
    kuramotoFrustratedCoupling θ_u θ_t δ =
      Real.sin (θ_u - θ_t) * Real.cos δ + Real.cos (θ_u - θ_t) * Real.sin δ ∧
    kuramotoFrustratedCoupling θ_u θ_t δ + kuramotoFrustratedCoupling θ_t θ_u δ =
      2 * Real.cos (θ_u - θ_t) * Real.sin δ ∧
    kuramotoFrustratedCoupling θ_u θ_t δ - kuramotoFrustratedCoupling θ_t θ_u δ =
      2 * Real.sin (θ_u - θ_t) * Real.cos δ ∧
    (kuramotoFrustratedCoupling θ_t θ_u (-δ) = -kuramotoFrustratedCoupling θ_u θ_t δ ∧
     kuramotoCoherenceEnergy θ_t θ_u (-δ) = kuramotoCoherenceEnergy θ_u θ_t δ) ∧
    (kuramotoFrustratedCoupling θ_t θ_u 0 = -kuramotoFrustratedCoupling θ_u θ_t 0 ∧
     kuramotoCoherenceEnergy θ_t θ_u 0 = kuramotoCoherenceEnergy θ_u θ_t 0) := by
  have h_id : kuramotoFrustratedCoupling θ_u θ_t δ =
      Real.sin (θ_u - θ_t) * Real.cos δ + Real.cos (θ_u - θ_t) * Real.sin δ :=
    Real.sin_add (θ_u - θ_t) δ
  have h_swap : kuramotoFrustratedCoupling θ_t θ_u δ =
      -Real.sin (θ_u - θ_t) * Real.cos δ + Real.cos (θ_u - θ_t) * Real.sin δ := by
    unfold kuramotoFrustratedCoupling
    rw [Real.sin_add]
    have hneg : θ_t - θ_u = -(θ_u - θ_t) := by ring
    rw [hneg, Real.sin_neg, Real.cos_neg]
  have h_parity_arg : (θ_t - θ_u) + (-δ) = -((θ_u - θ_t) + δ) := by ring
  refine ⟨h_id, by linarith, by linarith, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · unfold kuramotoFrustratedCoupling
    rw [h_parity_arg, Real.sin_neg]
  · unfold kuramotoCoherenceEnergy
    rw [h_parity_arg, Real.cos_neg]
  · unfold kuramotoFrustratedCoupling
    have h0 : (θ_t - θ_u) + 0 = -((θ_u - θ_t) + 0) := by ring
    rw [h0, Real.sin_neg]
  · unfold kuramotoCoherenceEnergy
    have h0 : (θ_t - θ_u) + 0 = -((θ_u - θ_t) + 0) := by ring
    rw [h0, Real.cos_neg]

/-! ### Theorem 11: Petri-Net Incidence Kernel P/T-Invariant Orthogonality -/

/-- Petri-net incidence matrix action $(B \sigma)_p = \sum_{t} B_{p,t} \sigma_t$
(`arXiv:2610.29725`). -/
def petriApply {P T : ℕ} (B : Fin P → Fin T → ℝ) (σ : Fin T → ℝ) (p : Fin P) : ℝ :=
  ∑ t : Fin T, B p t * σ t

/-- Petri-net transpose incidence action $(B^\top w)_t = \sum_{p} B_{p,t} w_p$. -/
def petriTransposeApply {P T : ℕ} (B : Fin P → Fin T → ℝ) (w : Fin P → ℝ) (t : Fin T) : ℝ :=
  ∑ p : Fin P, B p t * w p

/-- Conserved place-invariant predicate $w \in \ker(B^\top)$. -/
def IsPInvariant {P T : ℕ} (B : Fin P → Fin T → ℝ) (w : Fin P → ℝ) : Prop :=
  ∀ t : Fin T, petriTransposeApply B w t = 0

/-- Cyclic transition-invariant predicate $\sigma \in \ker(B)$. -/
def IsTInvariant {P T : ℕ} (B : Fin P → Fin T → ℝ) (σ : Fin T → ℝ) : Prop :=
  ∀ p : Fin P, petriApply B σ p = 0

/-- Exact adjoint inner-product identity $\langle w, B \sigma \rangle = \langle B^\top w, \sigma \rangle$. -/
lemma petri_adjoint_inner {P T : ℕ} (B : Fin P → Fin T → ℝ)
    (w : Fin P → ℝ) (σ : Fin T → ℝ) :
    shellInner w (petriApply B σ) = shellInner (petriTransposeApply B w) σ := by
  unfold shellInner petriApply petriTransposeApply
  simp_rw [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun t _ => Finset.sum_congr rfl fun p _ => by ring

/-- **Theorem 11 (`petri_invariant_orthogonality`, `arXiv:2610.29725`)**:
For any Petri-net incidence matrix $B : \mathrm{Fin}\,P \to \mathrm{Fin}\,T \to \mathbb{R}$,
place weight vector $w$, initial marking $x$, and firing vector $\sigma$:
1. Every conserved P-invariant $w \in \ker(B^\top)$ is strictly orthogonal to every transition
   displacement $B \sigma$ ($\langle w, B \sigma \rangle = 0$) and strictly conserved across every
   reachable marking $x' = x + B \sigma$ ($\langle w, x + B \sigma \rangle = \langle w, x \rangle$).
2. Every cyclic T-invariant $\sigma \in \ker(B)$ produces zero net state displacement
   ($x + B \sigma = x$). -/
theorem petri_invariant_orthogonality {P T : ℕ} (B : Fin P → Fin T → ℝ)
    (w x : Fin P → ℝ) (σ : Fin T → ℝ) :
    (IsPInvariant B w →
      shellInner w (petriApply B σ) = 0 ∧
      shellInner w (fun p => x p + petriApply B σ p) = shellInner w x) ∧
    (IsTInvariant B σ →
      (fun p => x p + petriApply B σ p) = x) := by
  refine ⟨fun hw => ?_, fun hσ => funext fun p => by rw [hσ p, add_zero]⟩
  have horth : shellInner w (petriApply B σ) = 0 := by
    rw [petri_adjoint_inner]
    unfold shellInner
    exact Finset.sum_eq_zero fun t _ => by rw [hw t, zero_mul]
  have hcons : shellInner w (fun p => x p + petriApply B σ p) = shellInner w x := by
    have hsplit : shellInner w (fun p => x p + petriApply B σ p) =
        shellInner w x + shellInner w (petriApply B σ) := by
      unfold shellInner
      simp_rw [mul_add, Finset.sum_add_distrib]
    rw [hsplit, horth, add_zero]
  exact ⟨horth, hcons⟩

/-! ### Theorem 12: FPRM Contraction & Adaptive Cauchy Halting Residual Bound -/

/-- Euclidean distance $\|x - y\|_2 = \sqrt{\|x - y\|_2^2}$ on $\mathbb{R}^M$. -/
noncomputable def shellDist {M : ℕ} (x y : Fin M → ℝ) : ℝ :=
  Real.sqrt (shellEnergy (fun k => x k - y k))

/-- $k$-step unrolled fixed-point iteration $z_k = f^{[k]}(z_0)$. -/
def iterateMap {X : Type*} (f : X → X) (z₀ : X) : ℕ → X
  | 0 => z₀
  | k + 1 => f (iterateMap f z₀ k)

/-- Finite-dimensional Euclidean Cauchy–Schwarz inequality on $\mathbb{R}^M$. -/
lemma shellInner_sq_le {M : ℕ} (a b : Fin M → ℝ) :
    (shellInner a b) ^ 2 ≤ shellEnergy a * shellEnergy b := by
  set A := shellEnergy a
  set B := shellEnergy b
  set C := shellInner a b
  have hB_nn : 0 ≤ B := shellEnergy_nonneg b
  by_cases hB0 : B = 0
  · have hb0 : ∀ k : Fin M, b k = 0 := (shellEnergy_eq_zero_iff b).mp hB0
    have hC0 : C = 0 := by
      show shellInner a b = 0
      unfold shellInner
      exact Finset.sum_eq_zero fun k _ => by rw [hb0 k, mul_zero]
    rw [hC0, hB0]; ring_nf; rfl
  · have hB_pos : 0 < B := lt_of_le_of_ne hB_nn (Ne.symm hB0)
    have h_quad_nn : 0 ≤ shellEnergy (fun k => B * a k - C * b k) := shellEnergy_nonneg _
    have h_expand : shellEnergy (fun k => B * a k - C * b k) = B * (A * B - C ^ 2) := by
      have h1 : shellEnergy (fun k => B * a k - C * b k) =
          B ^ 2 * shellEnergy a - 2 * B * C * shellInner a b + C ^ 2 * shellEnergy b := by
        unfold shellEnergy shellInner
        simp_rw [Finset.mul_sum]
        rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun k _ => by ring
      have h2 : B ^ 2 * A - 2 * B * C * C + C ^ 2 * B = B * (A * B - C ^ 2) := by ring
      linarith [h1, h2]
    rw [h_expand] at h_quad_nn
    nlinarith

/-- Non-negativity of `shellDist`. -/
lemma shellDist_nonneg {M : ℕ} (x y : Fin M → ℝ) : 0 ≤ shellDist x y :=
  Real.sqrt_nonneg _

/-- Zero self-distance for `shellDist`. -/
lemma shellDist_self {M : ℕ} (x : Fin M → ℝ) : shellDist x x = 0 := by
  unfold shellDist shellEnergy shellInner
  simp

/-- Symmetry of `shellDist`. -/
lemma shellDist_symm {M : ℕ} (x y : Fin M → ℝ) : shellDist x y = shellDist y x := by
  unfold shellDist shellEnergy shellInner
  congr 1
  exact Finset.sum_congr rfl fun k _ => by ring

/-- Triangle inequality for Euclidean `shellDist` on $\mathbb{R}^M$. -/
lemma shellDist_triangle {M : ℕ} (x y z : Fin M → ℝ) :
    shellDist x z ≤ shellDist x y + shellDist y z := by
  set u : Fin M → ℝ := fun k => x k - y k
  set v : Fin M → ℝ := fun k => y k - z k
  have hxz : (fun k => x k - z k) = (fun k => u k + v k) := funext fun k => by ring
  unfold shellDist
  rw [hxz]
  have hu_nn : 0 ≤ shellEnergy u := shellEnergy_nonneg u
  have hv_nn : 0 ≤ shellEnergy v := shellEnergy_nonneg v
  have h_expand : shellEnergy (fun k => u k + v k) =
      shellEnergy u + 2 * shellInner u v + shellEnergy v := by
    unfold shellEnergy shellInner
    simp_rw [Finset.mul_sum]
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun k _ => by ring
  have hcs : shellInner u v ≤ Real.sqrt (shellEnergy u) * Real.sqrt (shellEnergy v) := by
    have hsq := shellInner_sq_le u v
    have hprod_nn : 0 ≤ Real.sqrt (shellEnergy u) * Real.sqrt (shellEnergy v) :=
      mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    have hprod_sq : (Real.sqrt (shellEnergy u) * Real.sqrt (shellEnergy v)) ^ 2 =
        shellEnergy u * shellEnergy v := by
      rw [mul_pow, Real.sq_sqrt hu_nn, Real.sq_sqrt hv_nn]
    nlinarith
  have hsum_nn : 0 ≤ Real.sqrt (shellEnergy u) + Real.sqrt (shellEnergy v) :=
    add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  have hle_sq : shellEnergy (fun k => u k + v k) ≤
      (Real.sqrt (shellEnergy u) + Real.sqrt (shellEnergy v)) ^ 2 := by
    have hsq_rhs : (Real.sqrt (shellEnergy u) + Real.sqrt (shellEnergy v)) ^ 2 =
        shellEnergy u + 2 * (Real.sqrt (shellEnergy u) * Real.sqrt (shellEnergy v)) +
        shellEnergy v := by
      nlinarith [Real.sq_sqrt hu_nn, Real.sq_sqrt hv_nn]
    linarith
  calc Real.sqrt (shellEnergy (fun k => u k + v k))
      ≤ Real.sqrt ((Real.sqrt (shellEnergy u) + Real.sqrt (shellEnergy v)) ^ 2) :=
        Real.sqrt_le_sqrt hle_sq
    _ = Real.sqrt (shellEnergy u) + Real.sqrt (shellEnergy v) :=
        Real.sqrt_sq hsum_nn

/-- **Theorem 12 (`fprm_contraction_cauchy_bound`, `arXiv:2606.18206`)**:
Let $f : X \to X$ be a Banach contraction with constant $0 \le q < 1$ under distance $d$
(`h_self`, `h_symm`, `h_tri`), with fixed point $z^\ast = f(z^\ast)$ and iterates
$z_k = f^{[k]}(z_0)$:
1. **Geometric displacement decay**: $d(z_{k+1}, z_k) \le q^k \, d(z_1, z_0)$.
2. **Exact a posteriori distance-to-fixed-point bound**:
   $$d(z_{k+1}, z^\ast) \le \frac{q}{1 - q} \, d(z_{k+1}, z_k).$$
3. **Adaptive Cauchy halting guarantee**: whenever $d(z_{k+1}, z_k) \le \varepsilon_{\mathrm{halt}}$,
   the fixed-point residual satisfies $d(z_{k+1}, z^\ast) \le \frac{q}{1 - q}\varepsilon_{\mathrm{halt}}$.
4. **Finite-horizon geometric Cauchy tail bound**: for every horizon $m \in \mathbb{N}$,
   $$d(z_k, z_{k+m}) \le \frac{1 - q^m}{1 - q} \, d(z_{k+1}, z_k).$$ -/
theorem fprm_contraction_cauchy_bound {X : Type*}
    (d : X → X → ℝ) (f : X → X) (q : ℝ) (z₀ z_star : X) (k : ℕ)
    (hq_nn : 0 ≤ q) (hq_lt : q < 1)
    (h_self : ∀ x, d x x = 0)
    (h_symm : ∀ x y, d x y = d y x)
    (h_tri : ∀ x y z, d x z ≤ d x y + d y z)
    (h_contr : ∀ x y, d (f x) (f y) ≤ q * d x y)
    (h_fix : f z_star = z_star) :
    let z := iterateMap f z₀
    d (z (k + 1)) (z k) ≤ q ^ k * d (z 1) (z 0) ∧
    d (z (k + 1)) z_star ≤ (q / (1 - q)) * d (z (k + 1)) (z k) ∧
    (∀ ε_halt : ℝ, d (z (k + 1)) (z k) ≤ ε_halt →
      d (z (k + 1)) z_star ≤ (q / (1 - q)) * ε_halt) ∧
    (∀ m : ℕ, d (z k) (z (k + m)) ≤ ((1 - q ^ m) / (1 - q)) * d (z (k + 1)) (z k)) := by
  dsimp only
  have h1mq_pos : 0 < 1 - q := by linarith
  have hstep_shift : ∀ n j : ℕ,
      d (iterateMap f z₀ (n + j + 1)) (iterateMap f z₀ (n + j)) ≤
        q ^ j * d (iterateMap f z₀ (n + 1)) (iterateMap f z₀ n) := by
    intro n j
    induction j with
    | zero => simp [iterateMap]
    | succ m ih =>
      have h1 : d (iterateMap f z₀ (n + (m + 1) + 1)) (iterateMap f z₀ (n + (m + 1))) ≤
          q * d (iterateMap f z₀ (n + m + 1)) (iterateMap f z₀ (n + m)) := by
        simpa [iterateMap, Nat.add_assoc] using
          h_contr (iterateMap f z₀ (n + m + 1)) (iterateMap f z₀ (n + m))
      have h2 := mul_le_mul_of_nonneg_left ih hq_nn
      calc d (iterateMap f z₀ (n + (m + 1) + 1)) (iterateMap f z₀ (n + (m + 1)))
          ≤ q * d (iterateMap f z₀ (n + m + 1)) (iterateMap f z₀ (n + m)) := h1
        _ ≤ q * (q ^ m * d (iterateMap f z₀ (n + 1)) (iterateMap f z₀ n)) := h2
        _ = q ^ (m + 1) * d (iterateMap f z₀ (n + 1)) (iterateMap f z₀ n) := by
            rw [pow_succ']; ring
  have h_decay : d (iterateMap f z₀ (k + 1)) (iterateMap f z₀ k) ≤
      q ^ k * d (iterateMap f z₀ 1) (iterateMap f z₀ 0) := by
    simpa [Nat.zero_add] using hstep_shift 0 k
  have h_aposteriori :
      d (iterateMap f z₀ (k + 1)) z_star ≤
        (q / (1 - q)) * d (iterateMap f z₀ (k + 1)) (iterateMap f z₀ k) := by
    have h1 : d (iterateMap f z₀ (k + 1)) z_star ≤ q * d (iterateMap f z₀ k) z_star := by
      have hc := h_contr (iterateMap f z₀ k) z_star
      simpa [iterateMap, h_fix] using hc
    have h2 : d (iterateMap f z₀ k) z_star ≤
        d (iterateMap f z₀ k) (iterateMap f z₀ (k + 1)) +
        d (iterateMap f z₀ (k + 1)) z_star :=
      h_tri _ _ _
    have h3 : q * d (iterateMap f z₀ k) z_star ≤
        q * (d (iterateMap f z₀ (k + 1)) (iterateMap f z₀ k) +
             d (iterateMap f z₀ (k + 1)) z_star) := by
      rw [h_symm (iterateMap f z₀ (k + 1)) (iterateMap f z₀ k)]
      exact mul_le_mul_of_nonneg_left h2 hq_nn
    have h4 : (1 - q) * d (iterateMap f z₀ (k + 1)) z_star ≤
        q * d (iterateMap f z₀ (k + 1)) (iterateMap f z₀ k) := by linarith
    have h5 := (le_div_iff₀' h1mq_pos).mpr h4
    calc d (iterateMap f z₀ (k + 1)) z_star
        ≤ q * d (iterateMap f z₀ (k + 1)) (iterateMap f z₀ k) / (1 - q) := h5
      _ = (q / (1 - q)) * d (iterateMap f z₀ (k + 1)) (iterateMap f z₀ k) := by ring
  refine ⟨h_decay, h_aposteriori, ?_, ?_⟩
  · intro ε_halt hε
    have hcoeff_nn : 0 ≤ q / (1 - q) := div_nonneg hq_nn (le_of_lt h1mq_pos)
    exact le_trans h_aposteriori (mul_le_mul_of_nonneg_left hε hcoeff_nn)
  · intro m
    induction m with
    | zero =>
      simp [h_self]
    | succ j ih =>
      have htri_step :
          d (iterateMap f z₀ k) (iterateMap f z₀ (k + (j + 1))) ≤
            d (iterateMap f z₀ k) (iterateMap f z₀ (k + j)) +
            d (iterateMap f z₀ (k + j)) (iterateMap f z₀ (k + j + 1)) := by
        simpa [Nat.add_assoc] using
          h_tri (iterateMap f z₀ k) (iterateMap f z₀ (k + j)) (iterateMap f z₀ (k + j + 1))
      have hj_step :
          d (iterateMap f z₀ (k + j)) (iterateMap f z₀ (k + j + 1)) ≤
            q ^ j * d (iterateMap f z₀ (k + 1)) (iterateMap f z₀ k) := by
        rw [h_symm]
        exact hstep_shift k j
      have hgeo :
          ((1 - q ^ j) / (1 - q)) + q ^ j = (1 - q ^ (j + 1)) / (1 - q) := by
        have hne : 1 - q ≠ 0 := ne_of_gt h1mq_pos
        field_simp [hne]
        rw [pow_succ']
        ring
      calc d (iterateMap f z₀ k) (iterateMap f z₀ (k + (j + 1)))
          ≤ d (iterateMap f z₀ k) (iterateMap f z₀ (k + j)) +
            d (iterateMap f z₀ (k + j)) (iterateMap f z₀ (k + j + 1)) := htri_step
        _ ≤ ((1 - q ^ j) / (1 - q)) * d (iterateMap f z₀ (k + 1)) (iterateMap f z₀ k) +
            q ^ j * d (iterateMap f z₀ (k + 1)) (iterateMap f z₀ k) := by linarith
        _ = (((1 - q ^ j) / (1 - q)) + q ^ j) * d (iterateMap f z₀ (k + 1)) (iterateMap f z₀ k) := by
            ring
        _ = ((1 - q ^ (j + 1)) / (1 - q)) * d (iterateMap f z₀ (k + 1)) (iterateMap f z₀ k) := by
            rw [hgeo]

/-- Euclidean shell specialization of Theorem 12 for `SlowFastTriadCascade` /
`ZenoAmygdalaController` adaptive Cauchy halting on $\mathbb{R}^M$. -/
theorem fprm_shellDist_cauchy_halting {M : ℕ}
    (f : (Fin M → ℝ) → (Fin M → ℝ)) (q ε_halt : ℝ)
    (z₀ z_star : Fin M → ℝ) (k : ℕ)
    (hq_nn : 0 ≤ q) (hq_lt : q < 1)
    (h_contr : ∀ x y, shellDist (f x) (f y) ≤ q * shellDist x y)
    (h_fix : f z_star = z_star)
    (h_halt : shellDist (iterateMap f z₀ (k + 1)) (iterateMap f z₀ k) ≤ ε_halt) :
    shellDist (iterateMap f z₀ (k + 1)) z_star ≤ (q / (1 - q)) * ε_halt :=
  (fprm_contraction_cauchy_bound shellDist f q z₀ z_star k hq_nn hq_lt
    shellDist_self shellDist_symm shellDist_triangle h_contr h_fix).2.2.1 ε_halt h_halt

/-! ### Theorem 13: Discrete Morse Strict Extremum Affine Scale Invariance -/

/-- Strictly positive affine transformation $(a \cdot v + b)(t) = a v(t) + b$ on a 1D signal. -/
def affineSignal (a b : ℝ) (v : ℤ → ℝ) (t : ℤ) : ℝ :=
  a * v t + b

/-- **Theorem 13 (`morse_extremum_affine_invariance`)**:
For any 1D signal $v : \mathbb{Z} \to \mathbb{R}$, index $t \in \mathbb{Z}$, and strictly positive
affine transformation $v'(t) = a v(t) + b$ ($a > 0$):
1. The 3-point discrete Morse impulse product scales quadratically:
   $$I_{\mathrm{Morse}}(a v + b, t) = a^2 \cdot I_{\mathrm{Morse}}(v, t).$$
2. The strict local extremum predicate $(v_t - v_{t-1})(v_t - v_{t+1}) > 0$ is strictly invariant:
   $$\mathrm{isMorseImpulse}(a v + b, t) \iff \mathrm{isMorseImpulse}(v, t).$$
3. The 3-point discrete Laplacian spike estimator scales linearly:
   $$\Delta_{3\mathrm{pt}}(a v + b, t) = a \cdot \Delta_{3\mathrm{pt}}(v, t).$$ -/
theorem morse_extremum_affine_invariance (v : ℤ → ℝ) (t : ℤ) (a b : ℝ) (ha : 0 < a) :
    morseImpulseProd (affineSignal a b v) t = a ^ 2 * morseImpulseProd v t ∧
    (isMorseImpulse (affineSignal a b v) t ↔ isMorseImpulse v t) ∧
    laplacian3pt (affineSignal a b v) t = a * laplacian3pt v t := by
  have h_prod : morseImpulseProd (affineSignal a b v) t = a ^ 2 * morseImpulseProd v t := by
    unfold morseImpulseProd deltaMinus deltaPlus affineSignal; ring
  have h_lap : laplacian3pt (affineSignal a b v) t = a * laplacian3pt v t := by
    unfold laplacian3pt deltaMinus deltaPlus affineSignal; ring
  have h_sq_pos : 0 < a ^ 2 := by positivity
  refine ⟨h_prod, ?_, h_lap⟩
  unfold isMorseImpulse
  rw [h_prod]
  exact mul_pos_iff_of_pos_left h_sq_pos

/-- Corollary (`morse_extremum_mad_zscore_invariance`):
MAD z-score normalization $z_t = (v_t - \mathrm{med}) / \sigma_{\mathrm{MAD}}$ ($\sigma_{\mathrm{MAD}} > 0$)
strictly preserves the 3-point discrete Morse strict extremum gate. -/
theorem morse_extremum_mad_zscore_invariance (v : ℤ → ℝ) (t : ℤ) (med σ_mad : ℝ)
    (hσ : 0 < σ_mad) :
    isMorseImpulse (fun k => (v k - med) / σ_mad) t ↔ isMorseImpulse v t := by
  have hfn : (fun k => (v k - med) / σ_mad) = affineSignal (1 / σ_mad) (-med / σ_mad) v := by
    funext k; unfold affineSignal; ring
  rw [hfn]
  exact (morse_extremum_affine_invariance v t (1 / σ_mad) (-med / σ_mad) (div_pos one_pos hσ)).2.1

/-! ### Theorem 14: Drift-JEPA Spherical Tangent Recovery & Fork-JEPA Confound Cancellation -/

/-- Spherical tangent projection of an excess vector $d \in \mathbb{R}^M$ onto
$T_v S^{M-1}$ (`Drift-JEPA`, `arXiv:2612.22331`):
$$(\Pi_{T_v S^{M-1}} d)_k = d_k - \frac{\langle d, v \rangle}{\|v\|_2^2} v_k.$$ -/
noncomputable def sphericalTangentProj {M : ℕ} (v d : Fin M → ℝ) (k : Fin M) : ℝ :=
  d k - (shellInner d v / shellEnergy v) * v k

/-- Unretracted Drift-JEPA tangent recovery update $v + \eta \cdot \Pi_{T_v S^{M-1}}(d)$. -/
noncomputable def driftRecoveryUpdate {M : ℕ} (η : ℝ) (v d : Fin M → ℝ) (k : Fin M) : ℝ :=
  v k + η * sphericalTangentProj v d k

/-- **Theorem 14a (`spherical_tangent_recovery_orthogonal`, `arXiv:2612.22331`)**:
For any nonzero vector $v : \mathrm{Fin}\,M \to \mathbb{R}$ (`v ≠ 0`) and excess vector
$d : \mathrm{Fin}\,M \to \mathbb{R}$, the spherical tangent projection
$d_{\mathrm{tan}} = d - \frac{\langle d, v \rangle}{\|v\|_2^2} v$ satisfies exact orthogonality
$$\langle v, d_{\mathrm{tan}} \rangle = 0.$$ -/
theorem spherical_tangent_recovery_orthogonal {M : ℕ} (v d : Fin M → ℝ)
    (hv : v ≠ 0) :
    shellInner v (sphericalTangentProj v d) = 0 := by
  have hv_ne : shellEnergy v ≠ 0 := fun h => hv <| funext ((shellEnergy_eq_zero_iff v).mp h)
  simp only [shellInner, sphericalTangentProj, mul_sub, sum_sub_distrib,
    mul_left_comm (v _), ← mul_sum, mul_comm (v _) (d _)]
  exact sub_eq_zero.mpr (div_mul_cancel₀ _ hv_ne).symm

/-- **Theorem 14b (`drift_recovery_step0_homotopy`, `arXiv:2612.22331`)**:
At recovery gain $\eta = 0$, the Drift-JEPA tangent recovery update reduces identically to $v$:
$$v + 0 \cdot d_{\mathrm{tan}} = v,$$
and its spherical retraction `sphericalRetract v (driftRecoveryUpdate 0 v d)` also equals $v$. -/
theorem drift_recovery_step0_homotopy {M : ℕ} (v d : Fin M → ℝ) :
    driftRecoveryUpdate 0 v d = v ∧
    sphericalRetract v (driftRecoveryUpdate 0 v d) = v := by
  have h : driftRecoveryUpdate 0 v d = v := funext fun _ => by simp [driftRecoveryUpdate]
  exact ⟨h, by simpa [h, sphericalTriadStep, tangentTriadStep] using sphericalTriadStep_zero 0 v v⟩

/-- **Theorem 14c (`fork_difference_cancels_shared_background`)**:
For any state space $S$, action space $A$, causal state-action representation
$f : S \to A \to (\mathrm{Fin}\,M \to \mathbb{R})$, and shared additive background confound
$b : S \to (\mathrm{Fin}\,M \to \mathbb{R})$, the cloned-state fork difference between two
actions $a_1, a_2 \in A$ from root state $s \in S$ cancels $b(s)$ identically both coordinatewise
and as vectors in $\mathbb{R}^M$:
$$(f(s, a_1) + b(s)) - (f(s, a_2) + b(s)) = f(s, a_1) - f(s, a_2).$$ -/
theorem fork_difference_cancels_shared_background {S A : Type*} {M : ℕ}
    (f : S → A → (Fin M → ℝ)) (b : S → (Fin M → ℝ))
    (s : S) (a₁ a₂ : A) :
    (∀ k : Fin M, (f s a₁ k + b s k) - (f s a₂ k + b s k) = f s a₁ k - f s a₂ k) ∧
    (fun k : Fin M => (f s a₁ k + b s k) - (f s a₂ k + b s k)) =
      (fun k : Fin M => f s a₁ k - f s a₂ k) :=
  ⟨fun _ => add_sub_add_right_eq_sub .., funext fun _ => add_sub_add_right_eq_sub ..⟩

/-! ### Theorem 15: DarkSnail v0.6.0 Role-Invariance & TTL-Gated Causal Subgoal Termination -/

/-- Active pixel support $\{p \in \iota \mid G(p) = c\}$ of color $c \in \mathrm{Fin}\,16$
in a finite-indexed 16-color grid $G : \iota \to \mathrm{Fin}\,16$. -/
def colorPixels {ι : Type*} [Fintype ι] (G : ι → Fin 16) (c : Fin 16) : Finset ι :=
  Finset.univ.filter fun p => G p = c

/-- Color-clear distance: remaining pixel count of role color $c$ in grid $G$. -/
def goalClearDist {ι : Type*} [Fintype ι] (G : ι → Fin 16) (c : Fin 16) : ℕ :=
  (colorPixels G c).card

/-- Pairwise count discrepancy $|N_G(c_1) - N_G(c_2)|$ between role colors $c_1, c_2$. -/
def goalMatchCountDist {ι : Type*} [Fintype ι] (G : ι → Fin 16) (c₁ c₂ : Fin 16) : ℕ :=
  Int.natAbs (((colorPixels G c₁).card : ℤ) - (colorPixels G c₂).card)

/-- L1 (Manhattan) distance between two 2D grid coordinates $(y_1, x_1)$ and $(y_2, x_2)$. -/
def gridL1Dist {H W : ℕ} (p q : Fin H × Fin W) : ℕ :=
  Int.natAbs ((p.1 : ℤ) - q.1) + Int.natAbs ((p.2 : ℤ) - q.2)

/-- $L_\infty$ (Chebyshev) distance between two 2D grid coordinates $(y_1, x_1)$ and $(y_2, x_2)$. -/
def gridChebyshevDist {H W : ℕ} (p q : Fin H × Fin W) : ℕ :=
  max (Int.natAbs ((p.1 : ℤ) - q.1)) (Int.natAbs ((p.2 : ℤ) - q.2))

/-- Pairwise minimum metric contact distance between the active pixel supports of role colors
$c_1, c_2$ under any pixel metric $d : \iota \to \iota \to \mathbb{N}$ (returning $\top$ when
either color is absent from the grid). -/
def goalContactDist {ι : Type*} [Fintype ι] (d : ι → ι → ℕ)
    (G : ι → Fin 16) (c₁ c₂ : Fin 16) : WithTop ℕ :=
  (colorPixels G c₁ ×ˢ colorPixels G c₂).inf fun pq => (d pq.1 pq.2 : WithTop ℕ)

/-- Palette permutation $\sigma \in S_{16}$ leaves the pixel support of every rebound color
$\sigma(c)$ identically unchanged: `colorPixels (σ ∘ G) (σ c) = colorPixels G c`. -/
theorem colorPixels_perm_invariant {ι : Type*} [Fintype ι]
    (G : ι → Fin 16) (σ : Equiv.Perm (Fin 16)) (c : Fin 16) :
    colorPixels (σ ∘ G) (σ c) = colorPixels G c := by
  simp only [colorPixels, Function.comp_apply, σ.injective.eq_iff]

/-- Any unary or binary goal functional depending on a grid solely through color pixel supports
is strictly invariant under palette permutations $\sigma \in S_{16}$ with role re-binding. -/
theorem support_goal_dist_perm_invariant {ι α : Type*} [Fintype ι]
    (f₁ : Finset ι → α) (f₂ : Finset ι → Finset ι → α)
    (G : ι → Fin 16) (σ : Equiv.Perm (Fin 16)) (c₁ c₂ : Fin 16) :
    f₁ (colorPixels (σ ∘ G) (σ c₁)) = f₁ (colorPixels G c₁) ∧
    f₂ (colorPixels (σ ∘ G) (σ c₁)) (colorPixels (σ ∘ G) (σ c₂)) =
      f₂ (colorPixels G c₁) (colorPixels G c₂) := by
  simp only [colorPixels_perm_invariant, and_self]

/-- **Theorem 15a (`role_goal_distance_perm_invariant`)**:
For any finite grid $G : \iota \to \mathrm{Fin}\,16$, pixel metric $d : \iota \to \iota \to \mathbb{N}$,
palette permutation $\sigma \in S_{16}$, and role colors $c_1, c_2 \in \mathrm{Fin}\,16$:
applying $\sigma$ to the grid and re-binding roles via $\sigma$ leaves `goalClearDist`,
`goalMatchCountDist`, and `goalContactDist` strictly invariant. -/
theorem role_goal_distance_perm_invariant {ι : Type*} [Fintype ι]
    (d : ι → ι → ℕ) (G : ι → Fin 16) (σ : Equiv.Perm (Fin 16)) (c₁ c₂ : Fin 16) :
    goalClearDist (σ ∘ G) (σ c₁) = goalClearDist G c₁ ∧
    goalMatchCountDist (σ ∘ G) (σ c₁) (σ c₂) = goalMatchCountDist G c₁ c₂ ∧
    goalContactDist d (σ ∘ G) (σ c₁) (σ c₂) = goalContactDist d G c₁ c₂ := by
  simp only [goalClearDist, goalMatchCountDist, goalContactDist,
    colorPixels_perm_invariant, and_self]

/-- Corollary (`role_goal_distance_2d_perm_invariant`):
2D finite-grid instantiation of Theorem 15a on $G : \mathrm{Fin}\,H \times \mathrm{Fin}\,W \to \mathrm{Fin}\,16$
for both L1 (`gridL1Dist`) and Chebyshev (`gridChebyshevDist`) contact distances. -/
theorem role_goal_distance_2d_perm_invariant {H W : ℕ}
    (G : Fin H × Fin W → Fin 16) (σ : Equiv.Perm (Fin 16)) (c₁ c₂ : Fin 16) :
    goalClearDist (σ ∘ G) (σ c₁) = goalClearDist G c₁ ∧
    goalMatchCountDist (σ ∘ G) (σ c₁) (σ c₂) = goalMatchCountDist G c₁ c₂ ∧
    goalContactDist gridL1Dist (σ ∘ G) (σ c₁) (σ c₂) =
      goalContactDist gridL1Dist G c₁ c₂ ∧
    goalContactDist gridChebyshevDist (σ ∘ G) (σ c₁) (σ c₂) =
      goalContactDist gridChebyshevDist G c₁ c₂ := by
  simp only [goalClearDist, goalMatchCountDist, goalContactDist,
    colorPixels_perm_invariant, and_self]

/-- Palette-agnostic lexicographic role key `(score(S), min(S))` for color $c$ with support
$S = \mathrm{colorPixels}(G, c)$ on a linearly ordered grid $\iota$ (e.g., row-major `(y, x)`),
returning $\top$ when $c$ is absent or ineligible (`elig S = false`). Setting `score := Finset.card`
recovers exact `(pixelCount, firstCoord)` tie-breaking without raw color-ID bias. -/
def roleKey {ι : Type*} [Fintype ι] [LinearOrder ι]
    (elig : Finset ι → Bool) (score : Finset ι → ℕ)
    (G : ι → Fin 16) (c : Fin 16) : WithTop (ℕ ×ₗ ι) :=
  if h : (colorPixels G c).Nonempty ∧ elig (colorPixels G c) = true then
    ↑(toLex (score (colorPixels G c), (colorPixels G c).min' h.1))
  else
    ⊤

/-- Re-binding color $c \mapsto \sigma(c)$ under $\sigma \in S_{16}$ leaves `roleKey` invariant. -/
theorem roleKey_perm_invariant {ι : Type*} [Fintype ι] [LinearOrder ι]
    (elig : Finset ι → Bool) (score : Finset ι → ℕ)
    (G : ι → Fin 16) (σ : Equiv.Perm (Fin 16)) (c : Fin 16) :
    roleKey elig score (σ ∘ G) (σ c) = roleKey elig score G c := by
  simp only [roleKey, colorPixels_perm_invariant]

/-- The minimum `(score, firstCoord)` key across all 16 colors is strictly $S_{16}$-invariant. -/
theorem inf_roleKey_perm_invariant {ι : Type*} [Fintype ι] [LinearOrder ι]
    (elig : Finset ι → Bool) (score : Finset ι → ℕ)
    (G : ι → Fin 16) (σ : Equiv.Perm (Fin 16)) :
    Finset.univ.inf (roleKey elig score (σ ∘ G)) = Finset.univ.inf (roleKey elig score G) := by
  refine le_antisymm (Finset.le_inf fun c _ => ?_) (Finset.le_inf fun c _ => ?_)
  · rw [← roleKey_perm_invariant elig score G σ c]
    exact Finset.inf_le (Finset.mem_univ (σ c))
  · rw [← σ.apply_symm_apply c, roleKey_perm_invariant]
    exact Finset.inf_le (Finset.mem_univ (σ.symm c))

/-- Distinct eligible present colors have strictly distinct `(score, firstCoord)` keys because
disjoint non-empty color supports cannot share their minimum grid coordinate. -/
theorem roleKey_injective_of_ne_top {ι : Type*} [Fintype ι] [LinearOrder ι]
    (elig : Finset ι → Bool) (score : Finset ι → ℕ)
    (G : ι → Fin 16) {c₁ c₂ : Fin 16}
    (h₁ : roleKey elig score G c₁ ≠ ⊤)
    (heq : roleKey elig score G c₁ = roleKey elig score G c₂) :
    c₁ = c₂ := by
  by_cases hc₁ : (colorPixels G c₁).Nonempty ∧ elig (colorPixels G c₁) = true
  · by_cases hc₂ : (colorPixels G c₂).Nonempty ∧ elig (colorPixels G c₂) = true
    · simp only [roleKey, dite_eq_left hc₁, dite_eq_left hc₂] at heq
      have hp : (colorPixels G c₁).min' hc₁.1 = (colorPixels G c₂).min' hc₂.1 := by
        simpa using congrArg (fun k => (ofLex k).2) (WithTop.coe_injective heq)
      have hm₁ := (Finset.mem_filter.mp (Finset.min'_mem (colorPixels G c₁) hc₁.1)).2
      have hm₂ := (Finset.mem_filter.mp (Finset.min'_mem (colorPixels G c₂) hc₂.1)).2
      exact hm₁.symm.trans (hp ▸ hm₂)
    · simp only [roleKey, dite_eq_left hc₁, dite_eq_right hc₂] at heq
      exact absurd heq WithTop.coe_ne_top
  · simp only [roleKey, dite_eq_right hc₁] at h₁
    exact absurd rfl h₁

/-- First coordinate of the winning eligible color under `(score, firstCoord)` ordering
(falling back to the minimum coordinate `min ι` when no color passes `elig`). -/
def extractRoleCoord {ι : Type*} [Fintype ι] [LinearOrder ι] [Nonempty ι]
    (elig : Finset ι → Bool) (score : Finset ι → ℕ) (G : ι → Fin 16) : ι :=
  WithTop.recTopCoe
    (Finset.univ.min' Finset.univ_nonempty)
    (fun k => (ofLex k).2)
    (Finset.univ.inf (roleKey elig score G))

/-- Coordinate-order role extractor `extractRole`: returns the unique eligible present color
minimizing `(score (colorPixels G c), firstCoord G c)` (e.g., `(pixelCount, firstCoord)` when
`score := Finset.card`), falling back to `G (min ι)` if no color passes `elig`. -/
def extractRole {ι : Type*} [Fintype ι] [LinearOrder ι] [Nonempty ι]
    (elig : Finset ι → Bool) (score : Finset ι → ℕ) (G : ι → Fin 16) : Fin 16 :=
  G (extractRoleCoord elig score G)

/-- **Theorem 15a (Role Extraction Equivariance, `extractRole_perm_equivariant`)**:
Any coordinate-order role selector determined purely by `(score, firstCoord)` over eligible
supports is strictly $S_{16}$-equivariant:
$$\mathrm{extractRole}(\sigma \circ G) = \sigma(\mathrm{extractRole}(G)).$$ -/
theorem extractRole_perm_equivariant {ι : Type*} [Fintype ι] [LinearOrder ι] [Nonempty ι]
    (elig : Finset ι → Bool) (score : Finset ι → ℕ)
    (G : ι → Fin 16) (σ : Equiv.Perm (Fin 16)) :
    extractRole elig score (σ ∘ G) = σ (extractRole elig score G) := by
  simp only [extractRole, extractRoleCoord, Function.comp_apply, inf_roleKey_perm_invariant]

/-- Optimality and strict uniqueness of `extractRole`: whenever at least one present color
passes `elig`, `c* = extractRole elig score G` is eligible, present, attains the global minimum
`(score, firstCoord)` key, and is the unique color attaining it. -/
theorem extractRole_is_unique_argmin {ι : Type*} [Fintype ι] [LinearOrder ι] [Nonempty ι]
    (elig : Finset ι → Bool) (score : Finset ι → ℕ) (G : ι → Fin 16)
    (hex : ∃ c, (colorPixels G c).Nonempty ∧ elig (colorPixels G c) = true) :
    let c_star := extractRole elig score G
    ((colorPixels G c_star).Nonempty ∧ elig (colorPixels G c_star) = true) ∧
    (∀ c, roleKey elig score G c_star ≤ roleKey elig score G c) ∧
    (∀ c, roleKey elig score G c = roleKey elig score G c_star → c = c_star) := by
  rcases Finset.exists_mem_eq_inf Finset.univ Finset.univ_nonempty (roleKey elig score G) with
    ⟨c₀, _, hmin⟩
  rcases hex with ⟨c₁, hc₁⟩
  have hne₀ : roleKey elig score G c₀ ≠ ⊤ := fun htop => by
    have hle : roleKey elig score G c₀ ≤ roleKey elig score G c₁ :=
      hmin ▸ Finset.inf_le (Finset.mem_univ c₁)
    rw [htop, top_le_iff] at hle
    simp only [roleKey, dite_eq_left hc₁] at hle
    exact WithTop.coe_ne_top hle
  have hc₀ : (colorPixels G c₀).Nonempty ∧ elig (colorPixels G c₀) = true := by
    by_contra h
    exact hne₀ (by simp only [roleKey, dite_eq_right h])
  have hstar : extractRole elig score G = c₀ := by
    unfold extractRole extractRoleCoord
    rw [hmin]
    simp only [roleKey, dite_eq_left hc₀, WithTop.recTopCoe_coe, ofLex_toLex]
    exact (Finset.mem_filter.mp (Finset.min'_mem (colorPixels G c₀) hc₀.1)).2
  dsimp only
  rw [hstar]
  exact ⟨hc₀, fun c => hmin ▸ Finset.inf_le (Finset.mem_univ c),
    fun c heq => (roleKey_injective_of_ne_top elig score G hne₀ heq.symm).symm⟩

/-- **Theorem 15a (End-to-End Composed Invariance, `role_extracted_goal_distance_perm_invariant`)**:
Composing coordinate-order role extraction (`extractRole`) with `role_goal_distance_perm_invariant`
guarantees exact $S_{16}$ invariance of `goalClearDist`, `goalMatchCountDist`, and
`goalContactDist` directly from raw grids without assuming pre-bound role colors. -/
theorem role_extracted_goal_distance_perm_invariant {ι : Type*}
    [Fintype ι] [LinearOrder ι] [Nonempty ι]
    (d : ι → ι → ℕ) (elig₁ elig₂ : Finset ι → Bool) (score₁ score₂ : Finset ι → ℕ)
    (G : ι → Fin 16) (σ : Equiv.Perm (Fin 16)) :
    goalClearDist (σ ∘ G) (extractRole elig₁ score₁ (σ ∘ G)) =
      goalClearDist G (extractRole elig₁ score₁ G) ∧
    goalMatchCountDist (σ ∘ G)
        (extractRole elig₁ score₁ (σ ∘ G)) (extractRole elig₂ score₂ (σ ∘ G)) =
      goalMatchCountDist G
        (extractRole elig₁ score₁ G) (extractRole elig₂ score₂ G) ∧
    goalContactDist d (σ ∘ G)
        (extractRole elig₁ score₁ (σ ∘ G)) (extractRole elig₂ score₂ (σ ∘ G)) =
      goalContactDist d G
        (extractRole elig₁ score₁ G) (extractRole elig₂ score₂ G) := by
  simp_rw [extractRole_perm_equivariant]
  exact role_goal_distance_perm_invariant d G σ _ _

/-- Abstract state of a TTL-gated `CausalSubgoalStack`:
- `remPushes`: remaining subgoal synthesis budget (initialized to $K_{\max}$),
- `ttls`: remaining TTL counters of all currently stacked subgoals (head = top of stack),
- `subgoalSteps`: cumulative number of subgoal-guided planner steps executed. -/
structure CausalSubgoalState where
  remPushes : ℕ
  ttls : List ℕ
  subgoalSteps : ℕ

/-- Initial empty `CausalSubgoalStack` state with push budget $K_{\max}$. -/
def CausalSubgoalState.init (K_max : ℕ) : CausalSubgoalState :=
  ⟨K_max, [], 0⟩

/-- Total remaining active TTL across all subgoals currently on the stack. -/
def CausalSubgoalState.activeTTL (s : CausalSubgoalState) : ℕ :=
  s.ttls.sum

/-- Lyapunov potential $\Phi_T(s) = \mathrm{remPushes}(s) \cdot T + \mathrm{activeTTL}(s)$
bounding the remaining subgoal-guided steps available from state $s$. -/
def CausalSubgoalState.potential (T : ℕ) (s : CausalSubgoalState) : ℕ :=
  s.remPushes * T + s.activeTTL

/-- Single valid state transition of a TTL-gated `CausalSubgoalStack` with per-subgoal TTL
cap $T$:
- `push`: spend 1 push budget to push a subgoal with $\mathrm{ttl} \le T$,
- `guidedStep`: execute 1 subgoal-guided step, decrementing the top subgoal's positive TTL,
- `guidedStepAndPop`: execute 1 subgoal-guided step that achieves/expires and pops the top subgoal,
- `pop`: pop the top subgoal without executing a subgoal-guided step (expiry/achievement/reset),
- `terminalStep`: execute a terminal goal-heuristic step when the stack is empty. -/
inductive CausalSubgoalStep (T : ℕ) : CausalSubgoalState → CausalSubgoalState → Prop
  | push {r ttl : ℕ} {rest : List ℕ} {steps : ℕ} (httl : ttl ≤ T) :
      CausalSubgoalStep T ⟨r + 1, rest, steps⟩ ⟨r, ttl :: rest, steps⟩
  | guidedStep {r t : ℕ} {rest : List ℕ} {steps : ℕ} :
      CausalSubgoalStep T ⟨r, (t + 1) :: rest, steps⟩ ⟨r, t :: rest, steps + 1⟩
  | guidedStepAndPop {r t : ℕ} {rest : List ℕ} {steps : ℕ} :
      CausalSubgoalStep T ⟨r, (t + 1) :: rest, steps⟩ ⟨r, rest, steps + 1⟩
  | pop {r t : ℕ} {rest : List ℕ} {steps : ℕ} :
      CausalSubgoalStep T ⟨r, t :: rest, steps⟩ ⟨r, rest, steps⟩
  | terminalStep {r steps : ℕ} :
      CausalSubgoalStep T ⟨r, [], steps⟩ ⟨r, [], steps⟩

/-- Single-step Lyapunov invariant: every `CausalSubgoalStep` preserves
$\Phi_T(s_2) + \mathrm{subgoalSteps}(s_2) \le \Phi_T(s_1) + \mathrm{subgoalSteps}(s_1)$
and is monotonically non-decreasing in `subgoalSteps`. -/
theorem causal_subgoal_step_invariant {T : ℕ} {s₁ s₂ : CausalSubgoalState}
    (h : CausalSubgoalStep T s₁ s₂) :
    s₂.potential T + s₂.subgoalSteps ≤ s₁.potential T + s₁.subgoalSteps ∧
    s₁.subgoalSteps ≤ s₂.subgoalSteps := by
  cases h <;>
    simp only [CausalSubgoalState.potential, CausalSubgoalState.activeTTL,
      List.sum_cons, add_mul, one_mul] <;>
    exact ⟨by omega, by omega⟩

/-- Multi-step trace lifting of `causal_subgoal_step_invariant` along any finite
execution trace `Relation.ReflTransGen (CausalSubgoalStep T)`. -/
theorem causal_subgoal_trace_invariant {T : ℕ} {s₁ s₂ : CausalSubgoalState}
    (h : Relation.ReflTransGen (CausalSubgoalStep T) s₁ s₂) :
    s₂.potential T + s₂.subgoalSteps ≤ s₁.potential T + s₁.subgoalSteps ∧
    s₁.subgoalSteps ≤ s₂.subgoalSteps := by
  induction h with
  | refl => exact ⟨le_rfl, le_rfl⟩
  | tail _ hstep ih =>
    have hs := causal_subgoal_step_invariant hstep
    exact ⟨le_trans hs.1 ih.1, le_trans ih.2 hs.2⟩

/-- **Theorem 15b (`causal_subgoal_stack_bounded_overhead`)**:
Starting from an empty `CausalSubgoalStack` with push budget $K_{\max}$ and per-subgoal TTL $T$,
every reachable state $s$ along any valid execution trace satisfies:
1. Potential-step conservation bound:
   $\mathrm{remPushes}(s) \cdot T + \mathrm{activeTTL}(s) + \mathrm{subgoalSteps}(s) \le K_{\max} \cdot T$.
2. Hard subgoal overhead cap: $\mathrm{subgoalSteps}(s) \le K_{\max} \cdot T$.
3. Guaranteed permanent return to the terminal goal heuristic at saturation:
   once $\mathrm{subgoalSteps}(s) = K_{\max} \cdot T$, every subsequent reachable state $s'$
   satisfies $\mathrm{subgoalSteps}(s') = K_{\max} \cdot T$ and $\mathrm{activeTTL}(s') = 0$. -/
theorem causal_subgoal_stack_bounded_overhead (K_max T : ℕ) {s : CausalSubgoalState}
    (h : Relation.ReflTransGen (CausalSubgoalStep T) (.init K_max) s) :
    s.potential T + s.subgoalSteps ≤ K_max * T ∧
    s.subgoalSteps ≤ K_max * T ∧
    (s.subgoalSteps = K_max * T → ∀ {s' : CausalSubgoalState},
      Relation.ReflTransGen (CausalSubgoalStep T) s s' →
      s'.subgoalSteps = K_max * T ∧ s'.activeTTL = 0) := by
  have hinit : (CausalSubgoalState.init K_max).potential T +
      (CausalSubgoalState.init K_max).subgoalSteps = K_max * T := by
    simp [CausalSubgoalState.init, CausalSubgoalState.potential, CausalSubgoalState.activeTTL]
  have hinv : s.potential T + s.subgoalSteps ≤ K_max * T :=
    hinit ▸ (causal_subgoal_trace_invariant h).1
  refine ⟨hinv, by omega, fun hsat {s'} h' => ?_⟩
  have htot : s'.potential T + s'.subgoalSteps ≤ K_max * T :=
    hinit ▸ (causal_subgoal_trace_invariant (h.trans h')).1
  have hmono : s.subgoalSteps ≤ s'.subgoalSteps := (causal_subgoal_trace_invariant h').2
  unfold CausalSubgoalState.potential at htot
  exact ⟨by omega, by omega⟩

private theorem nat_mono_bounded_eventually_const :
    ∀ (B : ℕ) (g : ℕ → ℕ), (∀ n, g n ≤ g (n + 1)) → (∀ n, g n ≤ B) →
      ∃ N, ∀ n ≥ N, g n = g N
  | 0, g, _, hB => ⟨0, fun n _ => by have := hB n; have := hB 0; omega⟩
  | B + 1, g, hmono, hB => by
    by_cases hhit : ∃ N, g N = B + 1
    · rcases hhit with ⟨N, hN⟩
      exact ⟨N, fun n hn => le_antisymm (hN ▸ hB n) (monotone_nat_of_le_succ hmono hn)⟩
    · exact nat_mono_bounded_eventually_const B g hmono fun n => by
        have := hB n; have : g n ≠ B + 1 := fun h => hhit ⟨n, h⟩; omega

/-- Corollary (`causal_subgoal_no_infinite_guided_loop`):
Along any infinite valid execution trace $f : \mathbb{N} \to \mathrm{CausalSubgoalState}$
starting from `.init K_max`, the cumulative subgoal-guided step count never exceeds
$K_{\max} \cdot T$ and stabilizes at some finite time $N$ (zero infinite subgoal loops). -/
theorem causal_subgoal_no_infinite_guided_loop (K_max T : ℕ)
    (f : ℕ → CausalSubgoalState)
    (h0 : f 0 = .init K_max)
    (hstep : ∀ n, CausalSubgoalStep T (f n) (f (n + 1))) :
    (∀ n, (f n).subgoalSteps ≤ K_max * T) ∧
    ∃ N, ∀ n ≥ N, (f n).subgoalSteps = (f N).subgoalSteps := by
  have hreach : ∀ n, Relation.ReflTransGen (CausalSubgoalStep T) (.init K_max) (f n) := fun n => by
    induction n with
    | zero => rw [h0]
    | succ k ih => exact ih.tail (hstep k)
  have hbound : ∀ n, (f n).subgoalSteps ≤ K_max * T :=
    fun n => (causal_subgoal_stack_bounded_overhead K_max T (hreach n)).2.1
  have hmono : ∀ n, (f n).subgoalSteps ≤ (f (n + 1)).subgoalSteps :=
    fun n => (causal_subgoal_step_invariant (hstep n)).2
  exact ⟨hbound, nat_mono_bounded_eventually_const (K_max * T) (fun n => (f n).subgoalSteps)
    hmono hbound⟩

/-! ### Theorem 16: DarkSnail v0.7.0 Finite Mirage Elimination under Empirical Sufficiency Falsification -/

/-- Abstract state of empirical sufficiency falsification over a finite predicate pool `P` and
finite latch-state space `Q`:
- `falsified`: set of `(predicate, latchState)` pairs empirically falsified as Level-1 mirages
  (satisfied at a non-terminal state without advancing the level),
- `detours`: cumulative number of terminal mirage detours incurred so far. -/
structure MirageFalsificationState (P Q : Type*) where
  falsified : Finset (P × Q)
  detours : ℕ

/-- Initial unfalsified state with zero recorded mirage pairs and zero detours. -/
def MirageFalsificationState.init {P Q : Type*} : MirageFalsificationState P Q :=
  ⟨∅, 0⟩

/-- Single valid transition of empirical sufficiency falsification with sufficient predicate set
`P_star : Finset P`:
- `falsifyMirage`: visiting a fresh Level-1-necessary-only mirage `(p, q)` with `p ∉ P_star` and
  `(p, q) ∉ s.falsified` records `(p, q)` permanently in `s.falsified` and increments `s.detours`,
- `validStep`: any valid step that does not visit a fresh mirage preserves `s`. -/
inductive MirageFalsificationStep {P Q : Type*} [DecidableEq P] [DecidableEq Q]
    (P_star : Finset P) :
    MirageFalsificationState P Q → MirageFalsificationState P Q → Prop
  | falsifyMirage {s : MirageFalsificationState P Q} {p : P} {q : Q}
      (hp : p ∉ P_star) (hfresh : (p, q) ∉ s.falsified) :
      MirageFalsificationStep P_star s ⟨insert (p, q) s.falsified, s.detours + 1⟩
  | validStep {s : MirageFalsificationState P Q} :
      MirageFalsificationStep P_star s s

/-- Single-step invariant of `MirageFalsificationStep`: every transition is monotone in both
`falsified` and `detours`, preserves `s.falsified ⊆ (Finset.univ \ P_star) ×ˢ Finset.univ`,
and preserves the exact detour count `s.detours = s.falsified.card`. -/
theorem mirage_falsification_step_invariant {P Q : Type*}
    [Fintype P] [DecidableEq P] [Fintype Q] [DecidableEq Q]
    {P_star : Finset P} {s₁ s₂ : MirageFalsificationState P Q}
    (h : MirageFalsificationStep P_star s₁ s₂) :
    s₁.falsified ⊆ s₂.falsified ∧
    s₁.detours ≤ s₂.detours ∧
    (s₁.falsified ⊆ (Finset.univ \ P_star) ×ˢ Finset.univ →
      s₂.falsified ⊆ (Finset.univ \ P_star) ×ˢ Finset.univ) ∧
    (s₁.detours = s₁.falsified.card → s₂.detours = s₂.falsified.card) := by
  cases h with
  | falsifyMirage hp hfresh =>
    refine ⟨Finset.subset_insert _ _, Nat.le_succ _, fun hsub => ?_, fun hcard => ?_⟩
    · refine Finset.insert_subset ?_ hsub
      exact Finset.mem_product.mpr ⟨Finset.mem_sdiff.mpr ⟨Finset.mem_univ _, hp⟩, Finset.mem_univ _⟩
    · rw [Finset.card_insert_of_notMem hfresh, hcard]
  | validStep =>
    exact ⟨Finset.Subset.rfl, le_rfl, id, id⟩

/-- **Theorem 16a (`mirage_falsification_bounded_detours`)**:
Along any finite trace `Relation.ReflTransGen (MirageFalsificationStep P_star) .init s` over a
finite predicate pool `P` and finite latch-state space `Q`:
1. Only mirage pairs are ever falsified: `s.falsified ⊆ (Finset.univ \ P_star) ×ˢ Finset.univ`.
2. Detour count matches the number of falsified mirage pairs: `s.detours = s.falsified.card`.
3. Total terminal mirage detours are bounded by `|P \ P_star| · |Q|`:
   `s.detours ≤ (Finset.univ \ P_star).card * Fintype.card Q`. -/
theorem mirage_falsification_bounded_detours {P Q : Type*}
    [Fintype P] [DecidableEq P] [Fintype Q] [DecidableEq Q]
    (P_star : Finset P) {s : MirageFalsificationState P Q}
    (h : Relation.ReflTransGen (MirageFalsificationStep P_star) .init s) :
    s.falsified ⊆ (Finset.univ \ P_star) ×ˢ Finset.univ ∧
    s.detours = s.falsified.card ∧
    s.detours ≤ (Finset.univ \ P_star).card * Fintype.card Q := by
  have hinv : s.falsified ⊆ (Finset.univ \ P_star) ×ˢ Finset.univ ∧
      s.detours = s.falsified.card := by
    induction h with
    | refl => exact ⟨Finset.empty_subset _, rfl⟩
    | tail _ hstep ih =>
      have hs := mirage_falsification_step_invariant hstep
      exact ⟨hs.2.2.1 ih.1, hs.2.2.2 ih.2⟩
  refine ⟨hinv.1, hinv.2, ?_⟩
  calc s.detours
    _ = s.falsified.card := hinv.2
    _ ≤ ((Finset.univ \ P_star) ×ˢ (Finset.univ : Finset Q)).card := Finset.card_le_card hinv.1
    _ = (Finset.univ \ P_star).card * Fintype.card Q := by
        rw [Finset.card_product, Finset.card_univ]

/-- **Theorem 16b (`mirage_falsification_eventual_valid_goal`)**:
Along any infinite valid trace `f : ℕ → MirageFalsificationState P Q` starting from `.init`:
1. Every state incurs at most `|P \ P_star| · |Q|` terminal mirage detours.
2. Both `detours` and `falsified` stabilize permanently at some finite time `N`
   (zero infinite mirage-detour loops).
3. Whenever `P_star.Nonempty`, at every time step `n` there exists a sufficient predicate
   `p ∈ P_star` that remains strictly unfalsified across all latch states `q : Q`. -/
theorem mirage_falsification_eventual_valid_goal {P Q : Type*}
    [Fintype P] [DecidableEq P] [Fintype Q] [DecidableEq Q]
    (P_star : Finset P)
    (f : ℕ → MirageFalsificationState P Q)
    (h0 : f 0 = .init)
    (hstep : ∀ n, MirageFalsificationStep P_star (f n) (f (n + 1))) :
    (∀ n, (f n).detours ≤ (Finset.univ \ P_star).card * Fintype.card Q) ∧
    (∃ N, ∀ n ≥ N, (f n).detours = (f N).detours ∧ (f n).falsified = (f N).falsified) ∧
    (P_star.Nonempty → ∀ n, ∃ p ∈ P_star, ∀ q : Q, (p, q) ∉ (f n).falsified) := by
  have hreach : ∀ n, Relation.ReflTransGen (MirageFalsificationStep P_star) .init (f n) := fun n => by
    induction n with
    | zero => rw [h0]
    | succ k ih => exact ih.tail (hstep k)
  have hsub : ∀ n, (f n).falsified ⊆ (Finset.univ \ P_star) ×ˢ Finset.univ :=
    fun n => (mirage_falsification_bounded_detours P_star (hreach n)).1
  have hcard : ∀ n, (f n).detours = (f n).falsified.card :=
    fun n => (mirage_falsification_bounded_detours P_star (hreach n)).2.1
  have hbound : ∀ n, (f n).detours ≤ (Finset.univ \ P_star).card * Fintype.card Q :=
    fun n => (mirage_falsification_bounded_detours P_star (hreach n)).2.2
  have hmono_det : ∀ n, (f n).detours ≤ (f (n + 1)).detours :=
    fun n => (mirage_falsification_step_invariant (hstep n)).2.1
  have hmono_fal : Monotone (fun n => (f n).falsified) :=
    monotone_nat_of_le_succ fun n => (mirage_falsification_step_invariant (hstep n)).1
  obtain ⟨N, hN⟩ := nat_mono_bounded_eventually_const
    ((Finset.univ \ P_star).card * Fintype.card Q) (fun n => (f n).detours) hmono_det hbound
  refine ⟨hbound, ⟨N, fun n hn => ?_⟩, ?_⟩
  · have hdet : (f n).detours = (f N).detours := hN n hn
    have hfal : (f n).falsified = (f N).falsified :=
      (Finset.eq_of_subset_of_card_le (hmono_fal hn)
        (le_of_eq (by rw [← hcard n, ← hcard N, hdet]))).symm
    exact ⟨hdet, hfal⟩
  · rintro ⟨p, hp⟩ n
    refine ⟨p, hp, fun q hmem => ?_⟩
    exact (Finset.mem_sdiff.mp (Finset.mem_product.mp (hsub n hmem)).1).2 hp

/-! ### Theorem 17: DarkSnail v0.8.0 Greedy-Anchored Best-of-K Sound Dominance & Playfield Subgrid Retrodiction Invariance -/

/-- First-verified non-falsified candidate selector for Greedy-Anchored Conditional Best-of-$K$
Goal-DSL decoding: scans `cands` in rank order and commits only the first candidate `h` accepted
by `ver` and not present in `falsified` (zero multi-rule union dilution). -/
def selectFirstVerified {H : Type*} [DecidableEq H]
    (ver : H → Bool) (falsified : Finset H) : List H → Option H
  | [] => none
  | h :: rest =>
      if ver h = true ∧ h ∉ falsified then some h
      else selectFirstVerified ver falsified rest

/-- Soundness membership lemma for `selectFirstVerified`: any committed candidate belongs to
`cands`, passes `ver`, and is not in `falsified`. -/
lemma selectFirstVerified_eq_some_props {H : Type*} [DecidableEq H]
    (ver : H → Bool) (falsified : Finset H) :
    ∀ (cands : List H) (h : H),
      selectFirstVerified ver falsified cands = some h →
      h ∈ cands ∧ ver h = true ∧ h ∉ falsified
  | [], _, h_eq => by simp [selectFirstVerified] at h_eq
  | a :: rest, h, h_eq => by
      unfold selectFirstVerified at h_eq
      split_ifs at h_eq with ha
      · simp only [Option.some.injEq] at h_eq
        subst h_eq
        exact ⟨List.mem_cons_self, ha.1, ha.2⟩
      · rcases selectFirstVerified_eq_some_props ver falsified rest h h_eq with ⟨hmem, hver, hnf⟩
        exact ⟨List.mem_cons_of_mem a hmem, hver, hnf⟩

/-- Exact coverage characterization of `selectFirstVerified`: selection succeeds if and only if
some candidate in `cands` is both verified and non-falsified. -/
lemma selectFirstVerified_isSome_iff {H : Type*} [DecidableEq H]
    (ver : H → Bool) (falsified : Finset H) :
    ∀ (cands : List H),
      (selectFirstVerified ver falsified cands).isSome = true ↔
        ∃ h ∈ cands, ver h = true ∧ h ∉ falsified
  | [] => by simp [selectFirstVerified]
  | a :: rest => by
      unfold selectFirstVerified
      split_ifs with ha
      · constructor
        · intro _
          exact ⟨a, List.mem_cons_self, ha.1, ha.2⟩
        · intro _
          rfl
      · rw [selectFirstVerified_isSome_iff ver falsified rest]
        constructor
        · rintro ⟨h, hmem, hver, hnf⟩
          exact ⟨h, List.mem_cons_of_mem a hmem, hver, hnf⟩
        · rintro ⟨h, hmem, hver, hnf⟩
          rcases List.mem_cons.mp hmem with rfl | hrest
          · exact (ha ⟨hver, hnf⟩).elim
          · exact ⟨h, hrest, hver, hnf⟩

/-- **Theorem 17a (`greedy_anchored_best_of_k_sound_dominance`)**:
For any sound retrodiction verifier `ver : H → Bool` (`∀ h, ver h = true → h ∈ V_star`),
falsified set `falsified : Finset H`, and greedy-anchored candidate list `h₀ :: rest`:
1. *Zero False-Positive Inflation:* for every candidate list `cands` (all $K \ge 1$),
   `selectFirstVerified ver falsified cands = some h → h ∈ V_star ∧ h ∉ falsified`.
2. *Exact Greedy-Anchor Preservation:* if the Rank-0 greedy anchor succeeds alone
   (`selectFirstVerified ver falsified [h₀] = some h₀`), then `h₀ :: rest` commits `some h₀`
   identically (zero dilution of `K = 1` greedy hits).
3. *Exact `pass@K` Coverage Equivalence:* `(selectFirstVerified ver falsified cands).isSome = true`
   if and only if `∃ h ∈ cands, ver h = true ∧ h ∉ falsified`.
4. *Monotonic `pass@K` Coverage Dominance:* any Rank-0 hit guarantees a `pass@K` hit on
   `h₀ :: rest`. -/
theorem greedy_anchored_best_of_k_sound_dominance {H : Type*} [DecidableEq H]
    (ver : H → Bool) (V_star : Set H) (falsified : Finset H)
    (h_sound : ∀ h : H, ver h = true → h ∈ V_star)
    (h₀ : H) (rest : List H) :
    (∀ cands : List H, ∀ h : H,
      selectFirstVerified ver falsified cands = some h → h ∈ V_star ∧ h ∉ falsified) ∧
    (selectFirstVerified ver falsified [h₀] = some h₀ →
      selectFirstVerified ver falsified (h₀ :: rest) = some h₀) ∧
    (∀ cands : List H,
      (selectFirstVerified ver falsified cands).isSome = true ↔
        ∃ h ∈ cands, ver h = true ∧ h ∉ falsified) ∧
    ((selectFirstVerified ver falsified [h₀]).isSome = true →
      (selectFirstVerified ver falsified (h₀ :: rest)).isSome = true) := by
  refine ⟨?_, ?_, selectFirstVerified_isSome_iff ver falsified, ?_⟩
  · intro cands h h_eq
    rcases selectFirstVerified_eq_some_props ver falsified cands h h_eq with ⟨_, hver, hnf⟩
    exact ⟨h_sound h hver, hnf⟩
  · intro h0_hit
    unfold selectFirstVerified at h0_hit ⊢
    split_ifs at h0_hit ⊢ with ha
    · rfl
    · simp [selectFirstVerified] at h0_hit
  · intro h0_some
    rw [selectFirstVerified_isSome_iff] at h0_some ⊢
    rcases h0_some with ⟨h, hmem, hver, hnf⟩
    rw [List.mem_singleton] at hmem
    exact ⟨h, hmem ▸ List.mem_cons_self, hver, hnf⟩

/-- Pixel-for-pixel agreement of two optional grid predictions restricted to a playfield
`P : Finset Coord`. -/
def agreeOnPlayfield {Coord Color : Type*} (P : Finset Coord) :
    Option (Coord → Color) → Option (Coord → Color) → Prop
  | none, none => True
  | some g₁, some g₂ => ∀ z ∈ P, g₁ z = g₂ z
  | _, _ => False

/-- Lifts a playfield-local click rule `localRule` (depending strictly on the grid restriction
`{z // z ∈ P} → Color`) into a full-canvas click operator that:
- returns `none` for every click coordinate `c ∉ P`, and
- when `c ∈ P` and `localRule` produces `some nextP`, updates only pixels `z ∈ P` while leaving
  all exogenous coordinates `z ∉ P` untouched (`g z`). -/
def liftPlayfieldLaw {Coord Color : Type*} [DecidableEq Coord]
    (P : Finset Coord)
    (localRule : ({z : Coord // z ∈ P} → Color) → Coord → Option (Coord → Color))
    (g : Coord → Color) (c : Coord) : Option (Coord → Color) :=
  if c ∈ P then
    match localRule (fun z => g z.1) c with
    | none => none
    | some nextP => some (fun z => if z ∈ P then nextP z else g z)
  else
    none

/-- **Theorem 17b (`playfield_subgrid_retrodiction_invariance`)**:
For any playfield `P : Finset Coord`, playfield-local click rule `localRule`, grid
`g : Coord → Color`, and exogenous HUD/clock perturbation `δ : (Coord → Color) → (Coord → Color)`
supported strictly on `Pᶜ` (`∀ h, ∀ z ∈ P, δ h z = h z`), the lifted playfield-scoped click
operator `law := liftPlayfieldLaw P localRule` satisfies:
1. *Playfield Support & Frame Preservation:* every predicted transition `law g c = some g'`
   requires `c ∈ P` and leaves every coordinate `z ∉ P` identical to `g z`.
2. *Playfield Pixel Invariance Under Exogenous $P^c$ Perturbations:* `law (δ g) c` and `law g c`
   agree pixel-for-pixel on every `z ∈ P` (`agreeOnPlayfield P (law (δ g) c) (law g c)`), and
   whenever `law g c = some g'` there exists `g''` with `law (δ g) c = some g''`,
   `∀ z ∈ P, g'' z = g' z`, and `∀ z ∉ P, g'' z = δ g z`.
3. *Zero False Predictions Outside $P$:* for every click coordinate `c ∉ P`,
   `law g c = none` and `law (δ g) c = none`. -/
theorem playfield_subgrid_retrodiction_invariance {Coord Color : Type*} [DecidableEq Coord]
    (P : Finset Coord)
    (localRule : ({z : Coord // z ∈ P} → Color) → Coord → Option (Coord → Color))
    (δ : (Coord → Color) → (Coord → Color))
    (hδ : ∀ h : Coord → Color, ∀ z ∈ P, δ h z = h z)
    (g : Coord → Color) :
    let law := liftPlayfieldLaw P localRule
    (∀ c g', law g c = some g' → c ∈ P ∧ ∀ z ∉ P, g' z = g z) ∧
    (∀ c, agreeOnPlayfield P (law (δ g) c) (law g c)) ∧
    (∀ c g', law g c = some g' →
      ∃ g'', law (δ g) c = some g'' ∧ (∀ z ∈ P, g'' z = g' z) ∧ (∀ z ∉ P, g'' z = δ g z)) ∧
    (∀ c, c ∉ P → law g c = none ∧ law (δ g) c = none) := by
  dsimp only
  have h_res : (fun z : {z : Coord // z ∈ P} => δ g z.1) = (fun z : {z : Coord // z ∈ P} => g z.1) := by
    funext z
    exact hδ g z.1 z.2
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro c g' h_eq
    unfold liftPlayfieldLaw at h_eq
    split_ifs at h_eq with hc
    cases h_lr : localRule (fun z => g z.1) c with
    | none => simp [h_lr] at h_eq
    | some nextP =>
      simp only [h_lr, Option.some.injEq] at h_eq
      subst h_eq
      exact ⟨hc, fun z hz => by simp [hz]⟩
  · intro c
    unfold liftPlayfieldLaw
    split_ifs with hc
    · rw [h_res]
      cases localRule (fun z => g z.1) c with
      | none => trivial
      | some nextP =>
        intro z hz
        simp [hz]
    · trivial
  · intro c g' h_eq
    unfold liftPlayfieldLaw at h_eq ⊢
    split_ifs at h_eq ⊢ with hc
    rw [h_res]
    cases h_lr : localRule (fun z => g z.1) c with
    | none => simp [h_lr] at h_eq
    | some nextP =>
      simp only [h_lr, Option.some.injEq] at h_eq
      subst h_eq
      exact ⟨fun z => if z ∈ P then nextP z else δ g z, rfl,
        fun z hz => by simp [hz], fun z hz => by simp [hz]⟩
  · intro c hc
    simp [liftPlayfieldLaw, hc]

end Ultrametric.Analysis.OcclusionTriad
