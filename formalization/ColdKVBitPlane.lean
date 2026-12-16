/-!
# DarkSnail: Bit-Plane Q8_0 Exact Argmax, Tiered Cold-KV Slab & Contiguous Window Expansion

Pure Lean 4 (zero external / Mathlib dependencies, `autoImplicit = false`) formalization
of three exactness and conservation theorem families on branch `feat/cold-kv-bitplane-expand`:

1. **Family A — Bit-Plane `Q8_0` LM Head Exact Argmax + Gemma 4 Logit Softcapping**:
   `q8_nibble_split_exact`, `q8_hi_nibble_residual_bounds`, `bitplane_v2_cauchy_schwarz_bound`,
   `bitplane_pruning_preserves_exact_argmax`, `strict_mono_preserves_argmax`, and
   `bitplane_pruning_softcap_preserves_exact_argmax` (`final_logit_softcapping`: `x ↦ s·tanh(x/s)`).
2. **Family B — CLOCK LRU Tiered Cold-KV Slab Soundness & Zero-Write Invariants**:
   `cold_kv_slab_capacity_le`, `cold_kv_slab_lookup_exact`, `cold_kv_clock_find_victim_unpinned`,
   `cold_kv_evict_insert_preserves_invariants` (RO `mmap`, `0 B` writes), and
   `cold_kv_pinned_never_evicted` (single-step and arbitrary finite eviction sequences).
3. **Family C — Contiguous Window Expansion (`EXPAND = W`) Budget Conservation**:
   `clamped_window_cardinality_le`, `expand_disjoint_cardinality_le_k`,
   `expand_window_budget_conservation`, and `expand_disjoint_full_width_budget_conservation`.
-/

namespace DarkSnail.ColdKVBitPlane

-- ============================================================================
-- Section 0: Self-Contained Rational, Summation & Finite-Cardinality Primitives
-- ============================================================================

def rat_abs (x : Rat) : Rat := if 0 ≤ x then x else -x
theorem rat_abs_nonneg (x : Rat) : 0 ≤ rat_abs x := by unfold rat_abs; split <;> grind
theorem rat_abs_sq (x : Rat) : rat_abs x * rat_abs x = x * x := by unfold rat_abs; split <;> grind
theorem rat_sub_le_of_abs_le {a b e : Rat} (h : rat_abs (a - b) ≤ e) : a ≤ b + e ∧ b - e ≤ a := by
  unfold rat_abs at h; split at h <;> grind

theorem rat_mul_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  have := Rat.mul_nonneg (by grind : 0 ≤ a) (by grind : 0 ≤ b)
  by_cases h0 : a * b = 0
  · have h1 : (a * b) * (a⁻¹ * b⁻¹) = 1 := by grind
    rw [h0] at h1; grind
  · grind

theorem rat_sq_nonneg (a : Rat) : 0 ≤ a * a := by
  by_cases h : 0 ≤ a
  · exact Rat.mul_nonneg h h
  · have := Rat.mul_nonneg (by grind : 0 ≤ -a) (by grind : 0 ≤ -a); grind

theorem rat_le_of_sq_le {a b : Rat} (_ha : 0 ≤ a) (hb : 0 ≤ b) (hsq : a * a ≤ b * b) : a ≤ b := by
  by_cases hle : a ≤ b
  · exact hle
  · have := rat_mul_pos (by grind : 0 < a - b) (by grind : 0 < a + b); grind

/-- Finite rational summation over `Fin n`. -/
def sum_rat : (n : Nat) → (Fin n → Rat) → Rat
  | 0, _ => 0
  | n + 1, f => sum_rat n (fun i => f i.castSucc) + f (Fin.last n)

theorem sum_rat_congr (n : Nat) (f g : Fin n → Rat) (h : ∀ i, f i = g i) :
    sum_rat n f = sum_rat n g := congrArg (sum_rat n) (funext h)
theorem sum_rat_zero (n : Nat) (f : Fin n → Rat) (hz : ∀ i, f i = 0) : sum_rat n f = 0 := by
  induction n with | zero => rfl | succ m ih => dsimp [sum_rat]; rw [ih _ (fun i => hz i.castSucc), hz (Fin.last m)]; grind
theorem sum_rat_add (n : Nat) (f g : Fin n → Rat) : sum_rat n (fun i => f i + g i) = sum_rat n f + sum_rat n g := by
  induction n with | zero => dsimp [sum_rat]; grind | succ m ih => dsimp [sum_rat]; rw [ih]; grind
theorem sum_rat_sub (n : Nat) (f g : Fin n → Rat) : sum_rat n (fun i => f i - g i) = sum_rat n f - sum_rat n g := by
  induction n with | zero => dsimp [sum_rat]; grind | succ m ih => dsimp [sum_rat]; rw [ih]; grind
theorem sum_rat_mul_left (n : Nat) (c : Rat) (f : Fin n → Rat) : sum_rat n (fun i => c * f i) = c * sum_rat n f := by
  induction n with | zero => dsimp [sum_rat]; grind | succ m ih => dsimp [sum_rat]; rw [ih]; grind
theorem sum_rat_nonneg (n : Nat) (f : Fin n → Rat) (h : ∀ i, 0 ≤ f i) : 0 ≤ sum_rat n f := by
  induction n with
  | zero => dsimp [sum_rat]; grind
  | succ m ih => dsimp [sum_rat]; have := ih _ (fun i => h i.castSucc); have := h (Fin.last m); grind

theorem sum_rat_eq_zero_of_nonneg (n : Nat) (f : Fin n → Rat)
    (hnn : ∀ i, 0 ≤ f i) (hz : sum_rat n f = 0) : ∀ i : Fin n, f i = 0 := by
  induction n with
  | zero => intro i; exact i.elim0
  | succ m ih =>
    dsimp [sum_rat] at hz
    have := sum_rat_nonneg m _ (fun i => hnn i.castSucc); have := hnn (Fin.last m)
    intro i; induction i using Fin.lastCases with
    | last => grind
    | cast j => exact ih _ (fun k => hnn k.castSucc) (by grind) j

/-- Exact finite discrete Cauchy–Schwarz inequality over `Fin n → Rat`. -/
theorem sum_rat_cauchy_schwarz (n : Nat) (a b : Fin n → Rat) :
    sum_rat n (fun i => a i * b i) * sum_rat n (fun i => a i * b i) ≤
    sum_rat n (fun i => a i * a i) * sum_rat n (fun i => b i * b i) := by
  let A := sum_rat n (fun i => a i * a i)
  let B := sum_rat n (fun i => b i * b i)
  let C := sum_rat n (fun i => a i * b i)
  have hB_nn : 0 ≤ B := sum_rat_nonneg n _ (fun i => rat_sq_nonneg (b i))
  by_cases hB0 : B = 0
  · have hb0 := sum_rat_eq_zero_of_nonneg n _ (fun i => rat_sq_nonneg (b i)) hB0
    have hC0 : C = 0 := sum_rat_zero n _ fun i => by have := hb0 i; grind
    show C * C ≤ A * B; rw [hC0, hB0]; grind
  · have hquad := sum_rat_nonneg n (fun i => (B * a i - C * b i) * (B * a i - C * b i)) (fun i => rat_sq_nonneg _)
    have hexp : sum_rat n (fun i => (B * a i - C * b i) * (B * a i - C * b i)) = B * (A * B - C * C) := by
      rw [sum_rat_congr n _ (fun i => (B * B) * (a i * a i) - (2 * B * C) * (a i * b i) + (C * C) * (b i * b i))
            (fun i => by grind), sum_rat_add, sum_rat_sub, sum_rat_mul_left, sum_rat_mul_left, sum_rat_mul_left]
      change (B * B) * A - (2 * B * C) * C + (C * C) * B = B * (A * B - C * C); grind
    rw [hexp] at hquad
    show C * C ≤ A * B
    by_cases hle : C * C ≤ A * B
    · exact hle
    · have := rat_mul_pos (by grind : 0 < B) (by grind : 0 < C * C - A * B); grind

def dot_rat (K : Nat) (x w : Fin K → Rat) : Rat := sum_rat K (fun i => x i * w i)
def norm_sq_rat (K : Nat) (x : Fin K → Rat) : Rat := sum_rat K (fun i => x i * x i)

theorem dot_rat_abs_le_of_sq (K : Nat) (a b : Fin K → Rat) {err : Rat}
    (herr : 0 ≤ err) (hsq : norm_sq_rat K a * norm_sq_rat K b ≤ err * err) :
    rat_abs (dot_rat K a b) ≤ err := by
  have hcs := sum_rat_cauchy_schwarz K a b
  exact rat_le_of_sq_le (rat_abs_nonneg _) herr (by rw [rat_abs_sq]; unfold dot_rat norm_sq_rat at *; grind)

/-- Finite natural-number summation over `Fin n`. -/
def sum_nat : (n : Nat) → (Fin n → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => sum_nat n (fun i => f i.castSucc) + f (Fin.last n)

theorem sum_nat_le (n : Nat) (f g : Fin n → Nat) (h : ∀ i, f i ≤ g i) : sum_nat n f ≤ sum_nat n g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ m ih => dsimp [sum_nat]; have := ih _ _ (fun i => h i.castSucc); have := h (Fin.last m); omega

theorem sum_nat_const (n c : Nat) : sum_nat n (fun _ => c) = n * c := by
  induction n with | zero => simp [sum_nat] | succ m ih => dsimp [sum_nat]; rw [ih, Nat.succ_mul]

/-- Exact finite cardinality of `{i : Fin n | P i = true}`. -/
def count_fin : (n : Nat) → (Fin n → Bool) → Nat
  | 0, _ => 0
  | n + 1, P => count_fin n (fun i => P i.castSucc) + if P (Fin.last n) then 1 else 0

theorem count_fin_le_n (n : Nat) (P : Fin n → Bool) : count_fin n P ≤ n := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ m ih => dsimp [count_fin]; have := ih (fun i => P i.castSucc); cases P (Fin.last m) <;> simp <;> omega

theorem count_fin_false (n : Nat) : count_fin n (fun _ => false) = 0 := by
  induction n with | zero => rfl | succ m ih => simp [count_fin, ih]

theorem count_fin_or_le (n : Nat) (P Q : Fin n → Bool) :
    count_fin n (fun i => P i || Q i) ≤ count_fin n P + count_fin n Q := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ m ih =>
    dsimp [count_fin]; have hih := ih (fun i => P i.castSucc) (fun i => Q i.castSucc)
    by_cases hp : P (Fin.last m) = true <;> by_cases hq : Q (Fin.last m) = true <;> simp [hp, hq] <;> omega

theorem count_fin_disjoint_or (n : Nat) (P Q : Fin n → Bool) (hdisj : ∀ i, (P i && Q i) = false) :
    count_fin n (fun i => P i || Q i) = count_fin n P + count_fin n Q := by
  induction n with
  | zero => rfl
  | succ m ih =>
    dsimp [count_fin]; have hlast := hdisj (Fin.last m); rw [ih _ _ (fun i => hdisj i.castSucc)]
    by_cases hp : P (Fin.last m) = true <;> by_cases hq : Q (Fin.last m) = true <;> simp_all <;> omega

-- ============================================================================
-- Section 1: Family A — Bit-Plane Q8_0 LM Head Exact Argmax + Logit Softcapping
-- ============================================================================

/-- Centered 4-bit high-nibble extraction `h = clamp((q + 8) / 16, -8, 7)` for `Q8_0`. -/
def q8_hi_nibble (q : Int) : Int :=
  let h := (q + 8) / 16
  if h < -8 then -8 else if 7 < h then 7 else h

/-- Family A (Part 1): Exact algebraic high/low nibble decomposition of a `Q8_0` weight. -/
theorem q8_nibble_split_exact (d : Rat) (q h : Int) :
    d * (q : Rat) = d * ((16 * h : Int) : Rat) + d * ((q - 16 * h : Int) : Rat) := by
  have : ((16 * h : Int) : Rat) + ((q - 16 * h : Int) : Rat) = (q : Rat) := by
    rw [← Rat.intCast_add]; congr 1; omega
  grind

/-- Exact integer residual bounds for centered `Q8_0` high-nibble quantization. -/
theorem q8_hi_nibble_residual_bounds (q : Int) (hlo : -128 ≤ q) (hhi : q ≤ 127) :
    (-8 ≤ q - 16 * q8_hi_nibble q ∧ q - 16 * q8_hi_nibble q ≤ 15) ∧
    (q ≤ 119 → -8 ≤ q - 16 * q8_hi_nibble q ∧ q - 16 * q8_hi_nibble q ≤ 7) := by
  unfold q8_hi_nibble; dsimp only
  by_cases h1 : (q + 8) / 16 < -8
  · simp [h1]; omega
  · by_cases h2 : 7 < (q + 8) / 16 <;> simp [h1, h2] <;> omega

theorem bitplane_nibble_decomp_dot (K : Nat) (x w w_hi w_lo : Fin K → Rat)
    (hdecomp : ∀ i : Fin K, w i = w_hi i + w_lo i) :
    dot_rat K x w - dot_rat K x w_hi = dot_rat K x w_lo := by
  unfold dot_rat; rw [← sum_rat_sub]; exact sum_rat_congr K _ _ fun i => by rw [hdecomp i]; grind

/-- Family A (Part 2 — V2 Discrete Cauchy–Schwarz Residual Bound):
    Exact upper bound `dot(x, w) ≤ dot(x, w_hi) + err` whenever `‖x‖₂² · ‖w_lo‖₂² ≤ err²`. -/
theorem bitplane_v2_cauchy_schwarz_bound (K : Nat) (x w w_hi w_lo : Fin K → Rat)
    (hdecomp : ∀ i : Fin K, w i = w_hi i + w_lo i) :
    (dot_rat K x w - dot_rat K x w_hi) * (dot_rat K x w - dot_rat K x w_hi) ≤
      norm_sq_rat K x * norm_sq_rat K w_lo ∧
    ∀ err : Rat, 0 ≤ err → norm_sq_rat K x * norm_sq_rat K w_lo ≤ err * err →
      rat_abs (dot_rat K x w - dot_rat K x w_hi) ≤ err ∧ dot_rat K x w ≤ dot_rat K x w_hi + err := by
  have hdiff := bitplane_nibble_decomp_dot K x w w_hi w_lo hdecomp
  refine ⟨by rw [hdiff]; exact sum_rat_cauchy_schwarz K x w_lo, fun err herr hsq => ?_⟩
  have habs : rat_abs (dot_rat K x w - dot_rat K x w_hi) ≤ err := by
    rw [hdiff]; exact dot_rat_abs_le_of_sq K x w_lo herr hsq
  exact ⟨habs, (rat_sub_le_of_abs_le habs).1⟩

/-- Exact first-index argmax predicate over `Fin V`. -/
def is_first_argmax (V : Nat) (score : Fin V → Rat) (r_star : Fin V) : Prop :=
  (∀ j : Fin V, score j ≤ score r_star) ∧ (∀ j : Fin V, j.val < r_star.val → score j < score r_star)

/-- Exact first-index argmax restricted to a Stage-2 survivor predicate `surv`. -/
def is_first_argmax_on (V : Nat) (score : Fin V → Rat) (surv : Fin V → Bool) (r_star : Fin V) : Prop :=
  surv r_star = true ∧
  (∀ j : Fin V, surv j = true → score j ≤ score r_star) ∧
  (∀ j : Fin V, surv j = true → j.val < r_star.val → score j < score r_star)

theorem is_first_argmax_unique (V : Nat) (score : Fin V → Rat) (r1 r2 : Fin V)
    (h1 : is_first_argmax V score r1) (h2 : is_first_argmax V score r2) : r1 = r2 := by
  have := h1.1 r2; have := h2.1 r1; apply Fin.ext
  by_cases hlt : r1.val < r2.val
  · have := h2.2 r1 hlt; grind
  · by_cases hgt : r2.val < r1.val
    · have := h1.2 r2 hgt; grind
    · omega

/-- Family A (Part 3 — Exact First-Index Argmax Preservation Under Stage-1 Pruning):
    Pruning rows strictly satisfying `ub j < best_exact - margin` (`margin ≥ 0`) retains `r_star`,
    prunes only rows strictly below `best_exact`, and uniquely preserves exact first-index argmax. -/
theorem bitplane_pruning_preserves_exact_argmax (V : Nat)
    (score ub : Fin V → Rat) (seed r_star : Fin V) (margin : Rat)
    (hmargin : 0 ≤ margin) (hub : ∀ j : Fin V, score j ≤ ub j) (hopt : is_first_argmax V score r_star) :
    let best_exact := score seed
    let surv := fun j : Fin V => decide (best_exact - margin ≤ ub j)
    (∀ j : Fin V, surv j = false → score j < best_exact) ∧
    surv r_star = true ∧ is_first_argmax_on V score surv r_star ∧
    (∀ r_surv : Fin V, is_first_argmax_on V score surv r_surv → r_surv = r_star) := by
  dsimp only
  have hpruned : ∀ j : Fin V, decide (score seed - margin ≤ ub j) = false → score j < score seed := by
    intro j hj; rw [decide_eq_false_iff_not] at hj; have := hub j; grind
  have hsurv_star : decide (score seed - margin ≤ ub r_star) = true := by
    rw [decide_eq_true_iff]; have := hopt.1 seed; have := hub r_star; grind
  refine ⟨hpruned, hsurv_star, ⟨hsurv_star, fun j _ => hopt.1 j, fun j _ => hopt.2 j⟩,
    fun r_surv hr => is_first_argmax_unique V score r_surv r_star ⟨?_, ?_⟩ hopt⟩
  · intro j; cases hsj : decide (score seed - margin ≤ ub j)
    · have := hpruned j hsj; have := hopt.1 seed; have := hr.2.1 r_star hsurv_star; grind
    · exact hr.2.1 j hsj
  · intro j hjlt; cases hsj : decide (score seed - margin ≤ ub j)
    · have := hpruned j hsj; have := hopt.1 seed; have := hr.2.1 r_star hsurv_star; grind
    · exact hr.2.2 j hsj hjlt

/-- Order reflection for strictly increasing maps on `Rat`. -/
theorem strict_mono_order_iff (f : Rat → Rat) (hmono : ∀ a b : Rat, a < b → f a < f b) (a b : Rat) :
    (f a ≤ f b ↔ a ≤ b) ∧ (f a < f b ↔ a < b) := by
  refine ⟨⟨fun h => ?_, fun h => ?_⟩, ⟨fun h => ?_, hmono a b⟩⟩
  · by_cases hab : a ≤ b
    · exact hab
    · have := hmono b a (by grind); grind
  · by_cases heq : a = b
    · subst heq; grind
    · have := hmono a b (by grind); grind
  · by_cases hab : a < b
    · exact hab
    · by_cases heq : a = b
      · subst heq; grind
      · have := hmono b a (by grind); grind

/-- Family A (Part 4 — Gemma 4 `final_logit_softcapping` Argmax Preservation):
    Any strictly increasing map `f` (such as `x ↦ s · tanh(x / s)` with `s = 30.0 > 0`)
    preserves exact first-index argmax identically on both full and Stage-2 pruned vocabularies. -/
theorem strict_mono_preserves_argmax (V : Nat) (score : Fin V → Rat)
    (f : Rat → Rat) (hmono : ∀ a b : Rat, a < b → f a < f b) (surv : Fin V → Bool) (r_star : Fin V) :
    (is_first_argmax V (fun j => f (score j)) r_star ↔ is_first_argmax V score r_star) ∧
    (is_first_argmax_on V (fun j => f (score j)) surv r_star ↔ is_first_argmax_on V score surv r_star) := by
  have hle := fun a b => (strict_mono_order_iff f hmono a b).1
  have hlt := fun a b => (strict_mono_order_iff f hmono a b).2
  refine ⟨⟨fun h => ⟨fun j => (hle _ _).mp (h.1 j), fun j hj => (hlt _ _).mp (h.2 j hj)⟩,
           fun h => ⟨fun j => (hle _ _).mpr (h.1 j), fun j hj => (hlt _ _).mpr (h.2 j hj)⟩⟩,
          ⟨fun h => ⟨h.1, fun j hs => (hle _ _).mp (h.2.1 j hs), fun j hs hj => (hlt _ _).mp (h.2.2 j hs hj)⟩,
           fun h => ⟨h.1, fun j hs => (hle _ _).mpr (h.2.1 j hs), fun j hs hj => (hlt _ _).mpr (h.2.2 j hs hj)⟩⟩⟩

/-- Family A (End-to-End Corollary): V2 Cauchy–Schwarz pruning followed by any strictly
    increasing logit softcap `f` returns the exact dense argmax `r_star`. -/
theorem bitplane_pruning_softcap_preserves_exact_argmax (V K : Nat)
    (x : Fin K → Rat) (W W_hi W_lo : Fin V → Fin K → Rat) (err : Fin V → Rat)
    (f : Rat → Rat) (hmono : ∀ a b : Rat, a < b → f a < f b)
    (seed r_star : Fin V) (margin : Rat) (hmargin : 0 ≤ margin)
    (hdecomp : ∀ j i, W j i = W_hi j i + W_lo j i) (herr_nn : ∀ j, 0 ≤ err j)
    (hsq : ∀ j, norm_sq_rat K x * norm_sq_rat K (W_lo j) ≤ err j * err j)
    (hopt : is_first_argmax V (fun j => dot_rat K x (W j)) r_star) :
    let score := fun j => dot_rat K x (W j)
    let surv := fun j => decide (score seed - margin ≤ dot_rat K x (W_hi j) + err j)
    surv r_star = true ∧ is_first_argmax_on V (fun j => f (score j)) surv r_star ∧
    (∀ r_surv : Fin V, is_first_argmax_on V (fun j => f (score j)) surv r_surv → r_surv = r_star) := by
  have hub : ∀ j, dot_rat K x (W j) ≤ dot_rat K x (W_hi j) + err j := fun j =>
    ((bitplane_v2_cauchy_schwarz_bound K x (W j) (W_hi j) (W_lo j) (hdecomp j)).2 (err j) (herr_nn j) (hsq j)).2
  have hpr := bitplane_pruning_preserves_exact_argmax V (fun j => dot_rat K x (W j))
    (fun j => dot_rat K x (W_hi j) + err j) seed r_star margin hmargin hub hopt
  exact ⟨hpr.2.1, (strict_mono_preserves_argmax V _ f hmono _ r_star).2.mpr hpr.2.2.1,
         fun r hr => hpr.2.2.2 r ((strict_mono_preserves_argmax V _ f hmono _ r).2.mp hr)⟩

-- ============================================================================
-- Section 2: Family B — CLOCK LRU Tiered Cold-KV Slab Soundness & Zero-Write
-- ============================================================================

/-- Fixed-capacity `M`-slot GPU resident slab caching blocks from an immutable `N`-block cold store. -/
structure ColdKVSlab (N M : Nat) (α : Type) where
  slot_of : Fin M → Option (Fin N)
  data : Fin M → α
  ref_bit : Fin M → Bool
  pinned : Fin M → Bool

/-- Residency soundness invariant: every occupied slab slot mirrors `cold` identically. -/
def slab_residency_inv {N M : Nat} {α : Type} (cold : Fin N → α) (slab : ColdKVSlab N M α) : Prop :=
  ∀ (s : Fin M) (b : Fin N), slab.slot_of s = some b → slab.data s = cold b

/-- Number of currently occupied slots in the fixed-capacity slab. -/
def slab_resident_count {N M : Nat} {α : Type} (slab : ColdKVSlab N M α) : Nat :=
  count_fin M (fun s => (slab.slot_of s).isSome)

/-- Slab capacity invariant: active resident slots never exceed fixed capacity `M`. -/
theorem cold_kv_slab_capacity_le {N M : Nat} {α : Type} (slab : ColdKVSlab N M α) :
    slab_resident_count slab ≤ M := count_fin_le_n M (fun s => (slab.slot_of s).isSome)

def slab_find_slot_aux {N M : Nat} {α : Type} (slab : ColdKVSlab N M α) (b : Fin N) :
    (k : Nat) → (k ≤ M) → Option (Fin M)
  | 0, _ => none
  | k + 1, hk =>
    let s : Fin M := ⟨k, hk⟩
    if slab.slot_of s = some b then some s else slab_find_slot_aux slab b k (Nat.le_of_lt hk)

def slab_find_slot {N M : Nat} {α : Type} (slab : ColdKVSlab N M α) (b : Fin N) : Option (Fin M) :=
  slab_find_slot_aux slab b M (Nat.le_refl M)

theorem slab_find_slot_aux_spec {N M : Nat} {α : Type} (slab : ColdKVSlab N M α) (b : Fin N) :
    ∀ (k : Nat) (hk : k ≤ M) (s : Fin M), slab_find_slot_aux slab b k hk = some s → slab.slot_of s = some b
  | 0, _, _, h => by simp [slab_find_slot_aux] at h
  | k + 1, hk, s, h => by
    unfold slab_find_slot_aux at h; dsimp only at h
    split at h
    · next hmatch => rw [(Option.some.inj h).symm]; exact hmatch
    · exact slab_find_slot_aux_spec slab b k (Nat.le_of_lt hk) s h

/-- Family B (Part 1 — Exact Slab Lookup): every direct or scan hit returns `cold b` identically. -/
theorem cold_kv_slab_lookup_exact {N M : Nat} {α : Type}
    (cold : Fin N → α) (slab : ColdKVSlab N M α) (hinv : slab_residency_inv cold slab) (b : Fin N) :
    (∀ s : Fin M, slab.slot_of s = some b → slab.data s = cold b) ∧
    (∀ s : Fin M, slab_find_slot slab b = some s → slab.data s = cold b) :=
  ⟨fun s hs => hinv s b hs, fun s hs => hinv s b (slab_find_slot_aux_spec slab b M (Nat.le_refl M) s hs)⟩

/-- CLOCK second-chance bit clear on an unpinned slot (never mutates `slot_of`, `data`, or `cold`). -/
def cold_kv_clock_clear {N M : Nat} {α : Type} (slab : ColdKVSlab N M α) (s : Fin M) : ColdKVSlab N M α :=
  { slab with ref_bit := fun i => if i = s && !slab.pinned s then false else slab.ref_bit i }

/-- Bounded CLOCK victim scan (`fuel` steps, e.g. `2 * M`): guaranteed termination even if all
    slots are pinned (`returns none`), and every returned victim is unpinned. -/
def cold_kv_clock_find_victim {N M : Nat} {α : Type} (hM : 0 < M)
    (slab : ColdKVSlab N M α) (hand : Nat) : Nat → Option (Fin M) × ColdKVSlab N M α
  | 0 => (none, slab)
  | fuel + 1 =>
    let s : Fin M := ⟨hand % M, Nat.mod_lt hand hM⟩
    if slab.pinned s then cold_kv_clock_find_victim hM slab (hand + 1) fuel
    else if slab.ref_bit s then cold_kv_clock_find_victim hM (cold_kv_clock_clear slab s) (hand + 1) fuel
    else (some s, slab)

theorem cold_kv_clock_find_victim_unpinned {N M : Nat} {α : Type} (hM : 0 < M)
    (cold : Fin N → α) (slab : ColdKVSlab N M α) (hand fuel : Nat) (hinv : slab_residency_inv cold slab) :
    let res := cold_kv_clock_find_victim hM slab hand fuel
    slab_residency_inv cold res.2 ∧ res.2.slot_of = slab.slot_of ∧ res.2.data = slab.data ∧
    res.2.pinned = slab.pinned ∧ (∀ v : Fin M, res.1 = some v → slab.pinned v = false) := by
  induction fuel generalizing slab hand with
  | zero => exact ⟨hinv, rfl, rfl, rfl, fun _ h => by simp [cold_kv_clock_find_victim] at h⟩
  | succ k ih =>
    unfold cold_kv_clock_find_victim; dsimp only
    split
    · exact ih slab (hand + 1) hinv
    · next hnp =>
      split
      · exact ih (cold_kv_clock_clear slab ⟨hand % M, Nat.mod_lt hand hM⟩) (hand + 1) hinv
      · refine ⟨hinv, rfl, rfl, rfl, fun v hv => ?_⟩
        rw [(Option.some.inj hv).symm]
        cases hp : slab.pinned ⟨hand % M, Nat.mod_lt hand hM⟩
        · rfl
        · exact False.elim (hnp hp)

/-- Pin-guarded CLOCK eviction + read-only refill of slot `s` with block `b` from immutable `cold`
    (formalizing RO `mmap` `0 B` write immutability). -/
def cold_kv_evict_insert {N M : Nat} {α : Type}
    (cold : Fin N → α) (slab : ColdKVSlab N M α) (s : Fin M) (b : Fin N) : ColdKVSlab N M α :=
  if slab.pinned s then slab
  else { slot_of := fun i => if i = s then some b else slab.slot_of i
         data := fun i => if i = s then cold b else slab.data i
         ref_bit := fun i => if i = s then true else slab.ref_bit i
         pinned := slab.pinned }

/-- Family B (Part 2 — Evict/Refill Preserves Residency, Capacity & Read-Only Cold Immutability). -/
theorem cold_kv_evict_insert_preserves_invariants {N M : Nat} {α : Type}
    (cold : Fin N → α) (slab : ColdKVSlab N M α) (s : Fin M) (b : Fin N) (hinv : slab_residency_inv cold slab) :
    let slab' := cold_kv_evict_insert cold slab s b
    slab_residency_inv cold slab' ∧ slab_resident_count slab' ≤ M ∧ slab'.pinned = slab.pinned ∧
    (slab.pinned s = false → slab'.slot_of s = some b ∧ slab'.data s = cold b) := by
  unfold cold_kv_evict_insert
  cases hpin : slab.pinned s
  · simp only [Bool.false_eq_true, ↓reduceIte]
    refine ⟨fun i bi hi => ?_, cold_kv_slab_capacity_le _, trivial, fun _ => ⟨by simp, by simp⟩⟩
    by_cases his : i = s
    · subst his; simp only [↓reduceIte] at hi ⊢; rw [(Option.some.inj hi).symm]
    · simp only [his, ↓reduceIte] at hi ⊢; exact hinv i bi hi
  · simp only [↓reduceIte]; exact ⟨hinv, cold_kv_slab_capacity_le slab, trivial, fun h => by simp at h⟩

/-- Execute an arbitrary finite sequence of `(slot, block)` eviction/refill steps against RO `cold`. -/
def cold_kv_run_ops {N M : Nat} {α : Type} (cold : Fin N → α) :
    ColdKVSlab N M α → List (Fin M × Fin N) → ColdKVSlab N M α
  | slab, [] => slab
  | slab, (s, b) :: rest => cold_kv_run_ops cold (cold_kv_evict_insert cold slab s b) rest

/-- Family B (Part 3 — Pinned Slots Are Never Evicted Across Single or Arbitrary Eviction Steps). -/
theorem cold_kv_pinned_never_evicted {N M : Nat} {α : Type}
    (cold : Fin N → α) (slab : ColdKVSlab N M α) (p : Fin M) (hp : slab.pinned p = true) :
    (∀ (s : Fin M) (b : Fin N),
      (cold_kv_evict_insert cold slab s b).slot_of p = slab.slot_of p ∧
      (cold_kv_evict_insert cold slab s b).data p = slab.data p) ∧
    (∀ (ops : List (Fin M × Fin N)),
      (cold_kv_run_ops cold slab ops).slot_of p = slab.slot_of p ∧
      (cold_kv_run_ops cold slab ops).data p = slab.data p ∧
      (slab_residency_inv cold slab → slab_residency_inv cold (cold_kv_run_ops cold slab ops))) := by
  have hstep : ∀ (sl : ColdKVSlab N M α), sl.pinned p = true → ∀ (s : Fin M) (b : Fin N),
      (cold_kv_evict_insert cold sl s b).slot_of p = sl.slot_of p ∧
      (cold_kv_evict_insert cold sl s b).data p = sl.data p ∧
      (cold_kv_evict_insert cold sl s b).pinned p = true := fun sl hsp s b => by
    unfold cold_kv_evict_insert
    cases hps : sl.pinned s
    · have hne : p ≠ s := fun h => by subst h; rw [hsp] at hps; cases hps
      simp [hne, hsp]
    · simp [hsp]
  refine ⟨fun s b => ⟨(hstep slab hp s b).1, (hstep slab hp s b).2.1⟩, fun ops => ?_⟩
  induction ops generalizing slab with
  | nil => exact ⟨rfl, rfl, id⟩
  | cons hd tl ih =>
    rcases hd with ⟨s, b⟩; have hs := hstep slab hp s b
    have hrec := ih (cold_kv_evict_insert cold slab s b) hs.2.2
    exact ⟨hrec.1.trans hs.1, hrec.2.1.trans hs.2.1,
           fun hinv => hrec.2.2 (cold_kv_evict_insert_preserves_invariants cold slab s b hinv).1⟩

-- ============================================================================
-- Section 3: Family C — Contiguous Window Expansion (EXPAND = W) Conservation
-- ============================================================================

/-- Clamped contiguous window indicator `[lo, hi)` over strictly valid indices `Fin N`. -/
def window_mask (N lo hi : Nat) (i : Fin N) : Bool := decide (lo ≤ i.val ∧ i.val < hi)

theorem count_fin_window_mask (N lo hi : Nat) :
    count_fin N (window_mask N lo hi) = min hi N - min lo N := by
  induction N with
  | zero => simp [count_fin]
  | succ m ih =>
    dsimp [count_fin]; rw [show (fun i : Fin m => window_mask (m + 1) lo hi i.castSucc) = window_mask m lo hi from rfl, ih]
    unfold window_mask; dsimp only [Fin.val_last]; by_cases h : lo ≤ m ∧ m < hi <;> simp [h] <;> omega

theorem clamped_window_cardinality_le (N lo hi W : Nat) (hw : hi - lo ≤ W) :
    count_fin N (window_mask N lo hi) ≤ W ∧
    (hi = lo + W → lo + W ≤ N → count_fin N (window_mask N lo hi) = W) := by
  rw [count_fin_window_mask]; constructor <;> omega

/-- Union mask over `p` peak-centered contiguous windows in `Fin N`. -/
def union_masks (N : Nat) : (p : Nat) → (Fin p → Fin N → Bool) → Fin N → Bool
  | 0, _, _ => false
  | p + 1, ws, i => union_masks N p (fun j => ws j.castSucc) i || ws (Fin.last p) i

theorem union_masks_mem (N p : Nat) (ws : Fin p → Fin N → Bool) (j : Fin p) (i : Fin N)
    (hj : ws j i = true) : union_masks N p ws i = true := by
  induction p with
  | zero => exact j.elim0
  | succ m ih =>
    unfold union_masks; induction j using Fin.lastCases with
    | last => simp [hj]
    | cast j' => simp [ih (fun r => ws r.castSucc) j' hj]

theorem union_masks_disjoint_of_pairwise (N p : Nat) (ws : Fin (p + 1) → Fin N → Bool)
    (hdisj : ∀ a b : Fin (p + 1), a ≠ b → ∀ i : Fin N, (ws a i && ws b i) = false) (i : Fin N) :
    (union_masks N p (fun j => ws j.castSucc) i && ws (Fin.last p) i) = false := by
  cases hlast : ws (Fin.last p) i
  · simp
  · suffices hfalse : union_masks N p (fun j => ws j.castSucc) i = false by simp [hfalse]
    have hprev : ∀ j : Fin p, ws j.castSucc i = false := fun j => by
      have hd := hdisj j.castSucc (Fin.last p) (Fin.ne_of_lt j.isLt) i; rw [hlast] at hd; simpa using hd
    clear hdisj hlast
    induction p with
    | zero => rfl
    | succ m ih => unfold union_masks; simp [ih (fun j => ws j.castSucc) (fun j => hprev j.castSucc), hprev (Fin.last m)]

theorem count_fin_union_le (N p : Nat) (ws : Fin p → Fin N → Bool) :
    count_fin N (union_masks N p ws) ≤ sum_nat p (fun j => count_fin N (ws j)) := by
  induction p with
  | zero => exact Nat.le_of_eq (count_fin_false N)
  | succ m ih =>
    dsimp [union_masks, sum_nat]
    have h1 := count_fin_or_le N (union_masks N m (fun j => ws j.castSucc)) (ws (Fin.last m))
    have h2 := ih (fun j => ws j.castSucc); omega

theorem count_fin_union_disjoint (N p : Nat) (ws : Fin p → Fin N → Bool)
    (hdisj : ∀ a b : Fin p, a ≠ b → ∀ i : Fin N, (ws a i && ws b i) = false) :
    count_fin N (union_masks N p ws) = sum_nat p (fun j => count_fin N (ws j)) := by
  induction p with
  | zero => exact count_fin_false N
  | succ m ih =>
    dsimp [union_masks, sum_nat]
    rw [count_fin_disjoint_or N _ _ (union_masks_disjoint_of_pairwise N m ws hdisj),
        ih (fun j => ws j.castSucc) (fun a b hab => hdisj a.castSucc b.castSucc (fun h => hab (Fin.castSucc_inj.mp h)))]

/-- Family C (Part 1 — Disjoint Contiguous Window Expansion Cardinality Bound):
    Expanding `p` peaks into clamped contiguous windows `[lo j, hi j)` of width `≤ W` in `[0, N)`
    with `p * W ≤ k` yields strictly distinct indices in `[0, N)` with cardinality `≤ p * W ≤ k`,
    and exact cardinality `p * W` when pairwise disjoint and unclamped (`lo j + W ≤ N`). -/
theorem expand_disjoint_cardinality_le_k (N p W k : Nat) (lo hi : Fin p → Nat)
    (hwidth : ∀ j : Fin p, hi j - lo j ≤ W) (hbudget : p * W ≤ k) :
    let win := fun j : Fin p => window_mask N (lo j) (hi j)
    let expanded := union_masks N p win
    count_fin N expanded ≤ p * W ∧ count_fin N expanded ≤ k ∧
    ((∀ a b : Fin p, a ≠ b → ∀ i : Fin N, (win a i && win b i) = false) →
     (∀ j : Fin p, hi j = lo j + W ∧ lo j + W ≤ N) → count_fin N expanded = p * W) := by
  dsimp only
  have hle_sum := count_fin_union_le N p (fun j => window_mask N (lo j) (hi j))
  have hsum_le : sum_nat p (fun j => count_fin N (window_mask N (lo j) (hi j))) ≤ p * W := by
    rw [← sum_nat_const p W]
    exact sum_nat_le p _ _ (fun j => (clamped_window_cardinality_le N (lo j) (hi j) W (hwidth j)).1)
  refine ⟨Nat.le_trans hle_sum hsum_le, Nat.le_trans (Nat.le_trans hle_sum hsum_le) hbudget, fun hdisj hfull => ?_⟩
  rw [count_fin_union_disjoint N p _ hdisj,
      show (fun j : Fin p => count_fin N (window_mask N (lo j) (hi j))) = (fun _ => W) from
        funext fun j => (clamped_window_cardinality_le N (lo j) (hi j) W (hwidth j)).2 (hfull j).1 (hfull j).2,
      sum_nat_const]

/-- Family C (Part 2 — Exact `EXPAND = W` + Disjoint Fallback Budget Conservation):
    Backfilling `k - |expanded|` disjoint fallback indices onto `p` expanded clamped windows
    (`p * W ≤ k`) yields zero overlap, retains all expanded windows, and lands on exact cardinality `k`. -/
theorem expand_window_budget_conservation (N p W k : Nat)
    (lo hi : Fin p → Nat) (fallback : Fin N → Bool)
    (hwidth : ∀ j : Fin p, hi j - lo j ≤ W) (hbudget : p * W ≤ k)
    (hdisj_fb : ∀ i : Fin N, (union_masks N p (fun j => window_mask N (lo j) (hi j)) i && fallback i) = false)
    (hfb_card : count_fin N fallback = k - count_fin N (union_masks N p (fun j => window_mask N (lo j) (hi j)))) :
    let win := fun j : Fin p => window_mask N (lo j) (hi j)
    let expanded := union_masks N p win
    let final_sel := fun i : Fin N => expanded i || fallback i
    count_fin N expanded ≤ k ∧ (∀ i : Fin N, (expanded i && fallback i) = false) ∧
    (∀ (j : Fin p) (i : Fin N), win j i = true → final_sel i = true) ∧
    (∀ i : Fin N, fallback i = true → final_sel i = true) ∧ count_fin N final_sel = k := by
  have hexp := expand_disjoint_cardinality_le_k N p W k lo hi hwidth hbudget
  refine ⟨hexp.2.1, hdisj_fb,
          fun j i hj => by simp [union_masks_mem N p (fun r => window_mask N (lo r) (hi r)) j i hj],
          fun i hi => by simp [hi], ?_⟩
  rw [count_fin_disjoint_or N _ fallback hdisj_fb, hfb_card]; have := hexp.2.1; omega

/-- Family C (Exact `k - p * W` Disjoint Full-Width Backfill Corollary). -/
theorem expand_disjoint_full_width_budget_conservation (N p W k : Nat)
    (lo hi : Fin p → Nat) (fallback : Fin N → Bool) (hbudget : p * W ≤ k)
    (hfull : ∀ j : Fin p, hi j = lo j + W ∧ lo j + W ≤ N)
    (hdisj_win : ∀ a b : Fin p, a ≠ b → ∀ i : Fin N,
      (window_mask N (lo a) (hi a) i && window_mask N (lo b) (hi b) i) = false)
    (hdisj_fb : ∀ i : Fin N, (union_masks N p (fun j => window_mask N (lo j) (hi j)) i && fallback i) = false)
    (hfb_card : count_fin N fallback = k - p * W) :
    let expanded := union_masks N p (fun j => window_mask N (lo j) (hi j))
    count_fin N expanded = p * W ∧ count_fin N (fun i : Fin N => expanded i || fallback i) = k := by
  have hwidth : ∀ j : Fin p, hi j - lo j ≤ W := fun j => by have := (hfull j).1; omega
  have hexp_eq := (expand_disjoint_cardinality_le_k N p W k lo hi hwidth hbudget).2.2 hdisj_win hfull
  exact ⟨hexp_eq, (expand_window_budget_conservation N p W k lo hi fallback hwidth hbudget hdisj_fb
    (by rw [hexp_eq]; exact hfb_card)).2.2.2.2⟩

end DarkSnail.ColdKVBitPlane
