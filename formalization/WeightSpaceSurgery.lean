/-!
# DarkSnail: Weight-Space Surgery & Invariance Formalization

Pure Lean 4 (zero external / Mathlib dependencies, `autoImplicit = false`, zero `sorry`,
standard kernel axioms only) formalization of five mathematical invariant families for
DarkSnail Weight-Space Programming:

1. **Family 1 — Mean-Centering Argmax & Softcap Preservation**:
   `mean_center_exact_reconstruct`, `mean_center_preserves_order`,
   `mean_center_preserves_argmax`, `mean_center_softcap_preserves_argmax`.
2. **Family 2 — Orthogonal Rotation Inner-Product & Norm Invariance**:
   `orthogonal_dot_invariant`, `orthogonal_norm_sq_invariant`,
   `orthogonal_preserves_order`, `orthogonal_preserves_argmax`.
3. **Family 3 — Hadamard 2x2 / 4x4 & Rademacher Sign-Flip Orthogonality**:
   `hadamard2_scaled_dot`, `hadamard2_unnorm_dot_scale`, `hadamard2_unnorm_norm_sq_scale`,
   `hadamard4_is_orthogonal`, `hadamard4_dot_invariant`, `hadamard4_norm_sq_invariant`,
   `sign_flip_dot_invariant`, `sign_flip_norm_sq_invariant`.
4. **Family 4 — Stiefel-LoRA Step-0 Homotopy & Exact Stiefel Isometry**:
   `stiefel_lora_step0_homotopy`, `stiefel_factor_dot_preserving`,
   `stiefel_factor_norm_preserving`.
5. **Family 5 — Gemma 4 `attention_k_eq_v` Coupling Safety**:
   `gemma4_q_edit_preserves_v`, `gemma4_k_edit_perturbs_v`.
6. **Family 6 — Lossless 5-Bit Centered Bit-Plane Split & Exact 2x Residual Tightening**:
   `q8_hi5_lossless_split`, `q8_lo5_abs_bound`.
-/

namespace DarkSnail.WeightSpaceSurgery

-- ============================================================================
-- Section 0: Self-Contained Rational Linear-Algebra & Argmax Primitives
-- ============================================================================

/-- Finite rational summation over `Fin n`. -/
def sum_rat : (n : Nat) → (Fin n → Rat) → Rat
  | 0, _ => 0
  | n + 1, f => sum_rat n (fun i => f i.castSucc) + f (Fin.last n)

theorem sum_rat_congr (n : Nat) (f g : Fin n → Rat) (h : ∀ i, f i = g i) :
    sum_rat n f = sum_rat n g := congrArg (sum_rat n) (funext h)

theorem sum_rat_zero (n : Nat) (f : Fin n → Rat) (hz : ∀ i, f i = 0) :
    sum_rat n f = 0 := by induction n <;> grind [sum_rat]

theorem sum_rat_add (n : Nat) (f g : Fin n → Rat) :
    sum_rat n (fun i => f i + g i) = sum_rat n f + sum_rat n g := by induction n <;> grind [sum_rat]

theorem sum_rat_sub (n : Nat) (f g : Fin n → Rat) :
    sum_rat n (fun i => f i - g i) = sum_rat n f - sum_rat n g := by induction n <;> grind [sum_rat]

theorem sum_rat_mul_left (n : Nat) (c : Rat) (f : Fin n → Rat) :
    sum_rat n (fun i => c * f i) = c * sum_rat n f := by induction n <;> grind [sum_rat]

theorem sum_rat_mul_right (n : Nat) (f : Fin n → Rat) (c : Rat) :
    sum_rat n (fun i => f i * c) = sum_rat n f * c := by induction n <;> grind [sum_rat]

/-- Double-sum interchange (Fubini) for finite rational sums. -/
theorem sum_rat_swap (m n : Nat) (f : Fin m → Fin n → Rat) :
    sum_rat m (fun i => sum_rat n (fun j => f i j)) =
      sum_rat n (fun j => sum_rat m (fun i => f i j)) := by
  induction m with
  | zero => exact (sum_rat_zero n _ fun _ => rfl).symm
  | succ k ih => simp only [sum_rat, ih, ← sum_rat_add]

/-- Kronecker-delta sifting over `Fin n`. -/
theorem sum_rat_ite_eq (n : Nat) (i : Fin n) (f : Fin n → Rat) :
    sum_rat n (fun j => (if i = j then (1 : Rat) else 0) * f j) = f i := by
  induction n with
  | zero => exact i.elim0
  | succ m ih =>
    induction i using Fin.lastCases with
    | last => rw [sum_rat, sum_rat_zero m _ (fun j => by grind)]; grind
    | cast i' => rw [sum_rat]; simp only [Fin.castSucc_inj, ih]; grind

/-- Rational inner product over `Fin D → Rat`. -/
def dot_rat (D : Nat) (u v : Fin D → Rat) : Rat := sum_rat D (fun i => u i * v i)

/-- Squared Euclidean norm over `Fin D → Rat`. -/
def norm_sq_rat (D : Nat) (x : Fin D → Rat) : Rat := dot_rat D x x

/-- Matrix-vector product `(A x)_i = ⟨A_i, x⟩`. -/
def matvec_rat (m n : Nat) (A : Fin m → Fin n → Rat) (x : Fin n → Rat) : Fin m → Rat :=
  fun i => dot_rat n (A i) x

/-- Matrix transpose `(Aᵀ)_{j,i} = A_{i,j}`. -/
def transpose_rat (m n : Nat) (A : Fin m → Fin n → Rat) : Fin n → Fin m → Rat := fun j i => A i j

/-- Matrix multiplication `(A B)_{i,j} = ∑_t A_{i,t} B_{t,j}`. -/
def matmul_rat (m k n : Nat) (A : Fin m → Fin k → Rat) (B : Fin k → Fin n → Rat) :
    Fin m → Fin n → Rat :=
  fun i j => sum_rat k (fun t => A i t * B t j)

/-- Rational identity matrix `I_n`. -/
def eye_rat (n : Nat) : Fin n → Fin n → Rat := fun i j => if i = j then 1 else 0

/-- Exact first-index argmax predicate over `Fin V`. -/
def is_first_argmax (V : Nat) (score : Fin V → Rat) (r_star : Fin V) : Prop :=
  (∀ j : Fin V, score j ≤ score r_star) ∧
  (∀ j : Fin V, j.val < r_star.val → score j < score r_star)

/-- Order reflection for strictly increasing maps on `Rat` (e.g., Gemma 4 logit softcapping). -/
theorem strict_mono_order_iff (f : Rat → Rat) (hmono : ∀ a b : Rat, a < b → f a < f b) (a b : Rat) :
    (f a ≤ f b ↔ a ≤ b) ∧ (f a < f b ↔ a < b) := by
  have := hmono a b; have := hmono b a; grind

-- ============================================================================
-- Section 1: Family 1 — Mean-Centering Argmax & Softcap Preservation
-- ============================================================================

/-- Family 1 (Exact Reconstruction): subtracting a shared vector `μ` from `w` and adding
    back `⟨μ, x⟩` recovers `⟨w, x⟩` identically. -/
theorem mean_center_exact_reconstruct (D : Nat) (w mu x : Fin D → Rat) :
    dot_rat D (fun i => w i - mu i) x + dot_rat D mu x = dot_rat D w x := by
  rw [dot_rat, dot_rat, ← sum_rat_add]
  exact sum_rat_congr D _ _ fun i => by grind

/-- Family 1 (Pairwise Order Preservation): mean-centering all rows by a shared `μ`
    shifts every inner product by `-⟨μ, x⟩`, preserving exact `≤` and `<` order. -/
theorem mean_center_preserves_order (D : Nat) (w1 w2 mu x : Fin D → Rat) :
    (dot_rat D (fun i => w1 i - mu i) x ≤ dot_rat D (fun i => w2 i - mu i) x ↔
      dot_rat D w1 x ≤ dot_rat D w2 x) ∧
    (dot_rat D (fun i => w1 i - mu i) x < dot_rat D (fun i => w2 i - mu i) x ↔
      dot_rat D w1 x < dot_rat D w2 x) := by
  have := mean_center_exact_reconstruct D w1 mu x
  have := mean_center_exact_reconstruct D w2 mu x
  grind

/-- Family 1 (Argmax Preservation): subtracting any shared centroid `μ` from every
    vocabulary row preserves exact first-index greedy argmax identically. -/
theorem mean_center_preserves_argmax (V D : Nat) (W : Fin V → Fin D → Rat)
    (mu x : Fin D → Rat) (r_star : Fin V) :
    is_first_argmax V (fun r => dot_rat D (fun i => W r i - mu i) x) r_star ↔
      is_first_argmax V (fun r => dot_rat D (W r) x) r_star := by
  simp [is_first_argmax, mean_center_preserves_order]

/-- Family 1 (Softcap Preservation): exact mean-center reconstruction followed by any
    strictly increasing softcap `f` (e.g., Gemma 4's `30 * tanh(z / 30)`) preserves
    exact first-index argmax identically. -/
theorem mean_center_softcap_preserves_argmax (V D : Nat) (W : Fin V → Fin D → Rat)
    (mu x : Fin D → Rat) (f : Rat → Rat) (hmono : ∀ a b : Rat, a < b → f a < f b)
    (r_star : Fin V) :
    is_first_argmax V (fun r => f (dot_rat D (fun i => W r i - mu i) x + dot_rat D mu x)) r_star ↔
      is_first_argmax V (fun r => dot_rat D (W r) x) r_star := by
  simp [is_first_argmax, mean_center_exact_reconstruct, strict_mono_order_iff f hmono]

-- ============================================================================
-- Section 2: Family 2 — Orthogonal Rotation Inner-Product & Norm Invariance
-- ============================================================================

/-- Orthogonality predicate `Qᵀ Q = I_D`. -/
def is_orthogonal (D : Nat) (Q : Fin D → Fin D → Rat) : Prop :=
  ∀ i j : Fin D, matmul_rat D D D (transpose_rat D D Q) Q i j = eye_rat D i j

/-- Adjoint / bilinear identity `⟨A w, A x⟩ = ∑_j ∑_k (Aᵀ A)_{j,k} w_j x_k`. -/
theorem dot_rat_matvec_gram (m n : Nat) (A : Fin m → Fin n → Rat) (w x : Fin n → Rat) :
    dot_rat m (matvec_rat m n A w) (matvec_rat m n A x) =
      sum_rat n (fun j => w j * sum_rat n (fun k => matmul_rat n m n (transpose_rat m n A) A j k * x k)) := by
  simp only [dot_rat, matvec_rat, matmul_rat, transpose_rat, ← sum_rat_mul_right]
  simp only [← sum_rat_mul_left]
  rw [sum_rat_swap m n]
  exact sum_rat_congr n _ _ fun j =>
    Eq.trans (sum_rat_swap m n _) (sum_rat_congr n _ _ fun k => sum_rat_congr m _ _ fun i => by grind)

/-- Shared Gram-identity contraction: whenever `Aᵀ A = I_n`, `⟨A w, A x⟩ = ⟨w, x⟩`. -/
private theorem matvec_dot_eq_of_gram_eye (m n : Nat) (A : Fin m → Fin n → Rat)
    (hA : ∀ i j : Fin n, matmul_rat n m n (transpose_rat m n A) A i j = eye_rat n i j)
    (w x : Fin n → Rat) :
    dot_rat m (matvec_rat m n A w) (matvec_rat m n A x) = dot_rat n w x := by
  rw [dot_rat_matvec_gram]
  exact sum_rat_congr n _ _ fun j => by simp only [hA, eye_rat, sum_rat_ite_eq]

/-- Family 2 (Inner-Product Invariance): for any orthogonal `Q` (`Qᵀ Q = I_D`),
    `⟨Q w, Q x⟩ = ⟨w, x⟩` identically. -/
theorem orthogonal_dot_invariant (D : Nat) (Q : Fin D → Fin D → Rat)
    (hQ : is_orthogonal D Q) (w x : Fin D → Rat) :
    dot_rat D (matvec_rat D D Q w) (matvec_rat D D Q x) = dot_rat D w x :=
  matvec_dot_eq_of_gram_eye D D Q hQ w x

/-- Family 2 (Squared-Norm Invariance): for any orthogonal `Q`, `‖Q x‖₂² = ‖x‖₂²`. -/
theorem orthogonal_norm_sq_invariant (D : Nat) (Q : Fin D → Fin D → Rat)
    (hQ : is_orthogonal D Q) (x : Fin D → Rat) :
    norm_sq_rat D (matvec_rat D D Q x) = norm_sq_rat D x :=
  orthogonal_dot_invariant D Q hQ x x

/-- Family 2 (Order Preservation): orthogonal rotation preserves exact pairwise inner-product
    order (`≤` and `<`) identically. -/
theorem orthogonal_preserves_order (D : Nat) (Q : Fin D → Fin D → Rat)
    (hQ : is_orthogonal D Q) (w1 w2 x : Fin D → Rat) :
    (dot_rat D (matvec_rat D D Q w1) (matvec_rat D D Q x) ≤
      dot_rat D (matvec_rat D D Q w2) (matvec_rat D D Q x) ↔
      dot_rat D w1 x ≤ dot_rat D w2 x) ∧
    (dot_rat D (matvec_rat D D Q w1) (matvec_rat D D Q x) <
      dot_rat D (matvec_rat D D Q w2) (matvec_rat D D Q x) ↔
      dot_rat D w1 x < dot_rat D w2 x) := by
  simp [orthogonal_dot_invariant D Q hQ]

/-- Family 2 (Argmax Preservation): rotating every vocabulary row and query vector by `Q`
    preserves exact first-index greedy argmax identically. -/
theorem orthogonal_preserves_argmax (V D : Nat) (Q : Fin D → Fin D → Rat)
    (hQ : is_orthogonal D Q) (W : Fin V → Fin D → Rat) (x : Fin D → Rat) (r_star : Fin V) :
    is_first_argmax V (fun r => dot_rat D (matvec_rat D D Q (W r)) (matvec_rat D D Q x)) r_star ↔
      is_first_argmax V (fun r => dot_rat D (W r) x) r_star := by
  simp [orthogonal_dot_invariant D Q hQ]

-- ============================================================================
-- Section 3: Family 3 — Normalized Hadamard 2x2 / 4x4 & Sign-Flip Orthogonality
-- ============================================================================

/-- Elementary scaled `2 × 2` Walsh-Hadamard butterfly `H_2(s) (u0, u1) = (s (u0 + u1), s (u0 - u1))`. -/
def hadamard2_apply (s : Rat) (u : Fin 2 → Rat) : Fin 2 → Rat
  | ⟨0, _⟩ => s * (u ⟨0, by omega⟩ + u ⟨1, by omega⟩)
  | ⟨1, _⟩ => s * (u ⟨0, by omega⟩ - u ⟨1, by omega⟩)

/-- Exact expansion of a 2-element rational sum. -/
theorem sum_rat_two (f : Fin 2 → Rat) : sum_rat 2 f = f 0 + f 1 := by grind [sum_rat]

/-- Exact expansion of a 4-element rational sum. -/
theorem sum_rat_four (f : Fin 4 → Rat) : sum_rat 4 f = f 0 + f 1 + f 2 + f 3 := by grind [sum_rat]

/-- Family 3 (Scaled Hadamard 2x2 Inner-Product Scaling — unconditional over `Rat`):
    for every `s : Rat`, `⟨H_2(s) w, H_2(s) x⟩ = 2 s^2 ⟨w, x⟩`. -/
theorem hadamard2_scaled_dot (s : Rat) (w x : Fin 2 → Rat) :
    dot_rat 2 (hadamard2_apply s w) (hadamard2_apply s x) =
      (2 * (s * s)) * dot_rat 2 w x := by
  simp only [dot_rat, sum_rat_two, hadamard2_apply]; grind

/-- Family 3 (Unnormalized Hadamard 2x2 Butterfly Inner-Product Scaling):
    `⟨H_2(1) w, H_2(1) x⟩ = 2 ⟨w, x⟩`. -/
theorem hadamard2_unnorm_dot_scale (w x : Fin 2 → Rat) :
    dot_rat 2 (hadamard2_apply 1 w) (hadamard2_apply 1 x) = 2 * dot_rat 2 w x := by
  simpa using hadamard2_scaled_dot 1 w x

/-- Family 3 (Unnormalized Hadamard 2x2 Butterfly Squared-Norm Scaling):
    `‖H_2(1) x‖₂² = 2 ‖x‖₂²`. -/
theorem hadamard2_unnorm_norm_sq_scale (x : Fin 2 → Rat) :
    norm_sq_rat 2 (hadamard2_apply 1 x) = 2 * norm_sq_rat 2 x :=
  hadamard2_unnorm_dot_scale x x

/-- Unconditional rational `4 × 4` normalized Sylvester Walsh-Hadamard matrix `H_4` (`s = 1/2`). -/
def hadamard4_mat : Fin 4 → Fin 4 → Rat
  | ⟨0, _⟩, ⟨0, _⟩ => 1 / 2 | ⟨0, _⟩, ⟨1, _⟩ => 1 / 2 | ⟨0, _⟩, ⟨2, _⟩ => 1 / 2 | ⟨0, _⟩, ⟨3, _⟩ => 1 / 2
  | ⟨1, _⟩, ⟨0, _⟩ => 1 / 2 | ⟨1, _⟩, ⟨1, _⟩ => -(1 / 2) | ⟨1, _⟩, ⟨2, _⟩ => 1 / 2 | ⟨1, _⟩, ⟨3, _⟩ => -(1 / 2)
  | ⟨2, _⟩, ⟨0, _⟩ => 1 / 2 | ⟨2, _⟩, ⟨1, _⟩ => 1 / 2 | ⟨2, _⟩, ⟨2, _⟩ => -(1 / 2) | ⟨2, _⟩, ⟨3, _⟩ => -(1 / 2)
  | ⟨3, _⟩, ⟨0, _⟩ => 1 / 2 | ⟨3, _⟩, ⟨1, _⟩ => -(1 / 2) | ⟨3, _⟩, ⟨2, _⟩ => -(1 / 2) | ⟨3, _⟩, ⟨3, _⟩ => 1 / 2

/-- Family 3 (Exact Rational `H_4` Orthogonality): `H_4ᵀ H_4 = I_4` unconditionally in `Rat`. -/
theorem hadamard4_is_orthogonal : is_orthogonal 4 hadamard4_mat := by
  intro ⟨i, hi⟩ ⟨j, hj⟩
  simp only [matmul_rat, transpose_rat, eye_rat, sum_rat_four]
  rcases i with _ | _ | _ | _ | _ <;> rcases j with _ | _ | _ | _ | _ <;>
    first | omega | (simp [hadamard4_mat]; grind)

/-- Family 3 (Normalized `H_4` Inner-Product Invariance — unconditional over `Rat`). -/
theorem hadamard4_dot_invariant (w x : Fin 4 → Rat) :
    dot_rat 4 (matvec_rat 4 4 hadamard4_mat w) (matvec_rat 4 4 hadamard4_mat x) = dot_rat 4 w x :=
  orthogonal_dot_invariant 4 hadamard4_mat hadamard4_is_orthogonal w x

/-- Family 3 (Normalized `H_4` Squared-Norm Invariance — unconditional over `Rat`). -/
theorem hadamard4_norm_sq_invariant (x : Fin 4 → Rat) :
    norm_sq_rat 4 (matvec_rat 4 4 hadamard4_mat x) = norm_sq_rat 4 x :=
  orthogonal_norm_sq_invariant 4 hadamard4_mat hadamard4_is_orthogonal x

/-- Family 3 (Rademacher Sign-Flip Inner-Product Invariance):
    for any sign vector `s` with `s_i ∈ {-1, +1}`, coordinatewise sign-flipping
    preserves inner products identically. -/
theorem sign_flip_dot_invariant (D : Nat) (s w x : Fin D → Rat)
    (hs : ∀ i : Fin D, s i = 1 ∨ s i = -1) :
    dot_rat D (fun i => s i * w i) (fun i => s i * x i) = dot_rat D w x :=
  sum_rat_congr D _ _ fun i => by grind

/-- Family 3 (Rademacher Sign-Flip Squared-Norm Invariance). -/
theorem sign_flip_norm_sq_invariant (D : Nat) (s x : Fin D → Rat)
    (hs : ∀ i : Fin D, s i = 1 ∨ s i = -1) :
    norm_sq_rat D (fun i => s i * x i) = norm_sq_rat D x :=
  sign_flip_dot_invariant D s x x hs

-- ============================================================================
-- Section 4: Family 4 — Stiefel-LoRA Step-0 Homotopy & Stiefel Isometry
-- ============================================================================

/-- LoRA-perturbed linear map `(W + scale · B A)`. -/
def lora_weight (d_out d_in r : Nat) (W : Fin d_out → Fin d_in → Rat)
    (B : Fin d_out → Fin r → Rat) (A : Fin r → Fin d_in → Rat) (scale : Rat) :
    Fin d_out → Fin d_in → Rat :=
  fun i j => W i j + scale * matmul_rat d_out r d_in B A i j

/-- Row-orthonormality predicate on the Stiefel manifold `St(r, D)`: `A Aᵀ = I_r`. -/
def is_row_orthonormal (r D : Nat) (A : Fin r → Fin D → Rat) : Prop :=
  ∀ i j : Fin r, matmul_rat r D r A (transpose_rat r D A) i j = eye_rat r i j

/-- Family 4 (Step-0 Homotopy): at `B = 0`, `(W + scale · B A) x = W x` identically. -/
theorem stiefel_lora_step0_homotopy (d_out d_in r : Nat)
    (W : Fin d_out → Fin d_in → Rat) (A : Fin r → Fin d_in → Rat)
    (scale : Rat) (x : Fin d_in → Rat) :
    matvec_rat d_out d_in (lora_weight d_out d_in r W (fun _ _ => 0) A scale) x =
      matvec_rat d_out d_in W x := by
  funext i
  exact sum_rat_congr d_in _ _ fun j => by
    dsimp [lora_weight, matmul_rat]; rw [sum_rat_zero r _ (fun _ => by grind)]; grind

/-- Family 4 (Exact Stiefel Inner-Product Preservation):
    whenever `A Aᵀ = I_r`, the transpose lift `u ↦ Aᵀ u` preserves inner products identically. -/
theorem stiefel_factor_dot_preserving (r D : Nat) (A : Fin r → Fin D → Rat)
    (hA : is_row_orthonormal r D A) (u v : Fin r → Rat) :
    dot_rat D (matvec_rat D r (transpose_rat r D A) u)
              (matvec_rat D r (transpose_rat r D A) v) = dot_rat r u v :=
  matvec_dot_eq_of_gram_eye D r (transpose_rat r D A) hA u v

/-- Family 4 (Exact Stiefel Isometry):
    when `A Aᵀ = I_r`, `‖Aᵀ u‖₂² = ‖u‖₂²` identically for every `u ∈ ℝ^r`. -/
theorem stiefel_factor_norm_preserving (r D : Nat) (A : Fin r → Fin D → Rat)
    (hA : is_row_orthonormal r D A) (u : Fin r → Rat) :
    norm_sq_rat D (matvec_rat D r (transpose_rat r D A) u) = norm_sq_rat r u :=
  stiefel_factor_dot_preserving r D A hA u u

-- ============================================================================
-- Section 5: Family 5 — Gemma 4 `attention_k_eq_v` Coupling Safety
-- ============================================================================

/-- Minimal Gemma 4 Global-layer attention projection bundle under `attention_k_eq_v = true`,
    where the value stream is coupled to `W_K` via `V = v_norm(W_K x)`. -/
structure Gemma4KEqVProjections (H D : Nat) where
  W_Q : Fin H → Fin D → Rat
  W_K : Fin H → Fin D → Rat

/-- Query projection `Q = W_Q x`. -/
def gemma4_q_stream {H D : Nat} (p : Gemma4KEqVProjections H D) (x : Fin D → Rat) : Fin H → Rat :=
  matvec_rat H D p.W_Q x

/-- Pre-norm shared key/value projection `K_raw = W_K x`. -/
def gemma4_k_raw_stream {H D : Nat} (p : Gemma4KEqVProjections H D) (x : Fin D → Rat) : Fin H → Rat :=
  matvec_rat H D p.W_K x

/-- Coupled value stream `V = v_norm(W_K x)` under Gemma 4's `attention_k_eq_v`. -/
def gemma4_v_stream {H D : Nat} (v_norm : (Fin H → Rat) → (Fin H → Rat))
    (p : Gemma4KEqVProjections H D) (x : Fin D → Rat) : Fin H → Rat :=
  v_norm (gemma4_k_raw_stream p x)

/-- Apply a weight edit `W_Q ↦ W_Q + Δ_Q` (leaving `W_K` untouched). -/
def gemma4_edit_q {H D : Nat} (p : Gemma4KEqVProjections H D) (dQ : Fin H → Fin D → Rat) :
    Gemma4KEqVProjections H D :=
  { W_Q := fun i j => p.W_Q i j + dQ i j, W_K := p.W_K }

/-- Apply a weight edit `W_K ↦ W_K + Δ_K` (leaving `W_Q` untouched). -/
def gemma4_edit_k {H D : Nat} (p : Gemma4KEqVProjections H D) (dK : Fin H → Fin D → Rat) :
    Gemma4KEqVProjections H D :=
  { W_Q := p.W_Q, W_K := fun i j => p.W_K i j + dK i j }

/-- Family 5 (Query-Edit Safety Under `attention_k_eq_v`):
    editing `W_Q ↦ W_Q + Δ_Q` leaves the coupled value stream `V = v_norm(W_K x)`
    identically unchanged for every normalization map `v_norm`. -/
theorem gemma4_q_edit_preserves_v (H D : Nat) (v_norm : (Fin H → Rat) → (Fin H → Rat))
    (p : Gemma4KEqVProjections H D) (dQ : Fin H → Fin D → Rat) (x : Fin D → Rat) :
    gemma4_v_stream v_norm (gemma4_edit_q p dQ) x = gemma4_v_stream v_norm p x :=
  rfl

/-- Family 5 (Key-Edit Value Perturbation Under `attention_k_eq_v`):
    editing `W_K ↦ W_K + Δ_K` shifts the pre-norm value stream identically by `Δ_K x`,
    and strictly perturbs it whenever `Δ_K x ≠ 0`. -/
theorem gemma4_k_edit_perturbs_v (H D : Nat) (p : Gemma4KEqVProjections H D)
    (dK : Fin H → Fin D → Rat) (x : Fin D → Rat) :
    (∀ i : Fin H,
      gemma4_k_raw_stream (gemma4_edit_k p dK) x i =
        gemma4_k_raw_stream p x i + matvec_rat H D dK x i) ∧
    ((∃ i : Fin H, matvec_rat H D dK x i ≠ 0) →
      gemma4_k_raw_stream (gemma4_edit_k p dK) x ≠ gemma4_k_raw_stream p x) := by
  suffices h : ∀ i : Fin H,
      gemma4_k_raw_stream (gemma4_edit_k p dK) x i =
        gemma4_k_raw_stream p x i + matvec_rat H D dK x i from
    ⟨h, fun ⟨i, hne⟩ heq => by have := congrFun heq i; grind⟩
  intro i; unfold gemma4_k_raw_stream gemma4_edit_k matvec_rat dot_rat
  rw [← sum_rat_add]; exact sum_rat_congr D _ _ fun j => by grind

-- ============================================================================
-- Section 6: Family 6 — Lossless 5-Bit Centered Bit-Plane Split
-- ============================================================================

/-- Centered 5-bit upper bit-plane `q8_hi5(q) = clamp((q + 4) / 8, -16, 15)`. -/
def q8_hi5 (q : Int) : Int := max (-16) (min 15 ((q + 4) / 8))

/-- Exact 5-bit lower residual `q8_lo5(q) = q - 8 * q8_hi5(q)`. -/
def q8_lo5 (q : Int) : Int := q - 8 * q8_hi5 q

/-- Family 6 (Lossless 5-Bit Centered Split): `8 * q8_hi5 q + q8_lo5 q = q` identically
    for every integer `q`. -/
theorem q8_hi5_lossless_split (q : Int) : 8 * q8_hi5 q + q8_lo5 q = q := by
  unfold q8_lo5; omega

/-- Family 6 (Exact 2x Residual Tightening): for every `q ∈ [-128, 123]`, the 5-bit
    lower residual lies strictly in `[-4, 3]` (half the `[-8, 7]` 4-bit residual range). -/
theorem q8_lo5_abs_bound (q : Int) (hlo : -128 ≤ q) (hhi : q ≤ 123) :
    -4 ≤ q8_lo5 q ∧ q8_lo5 q ≤ 3 := by
  unfold q8_lo5 q8_hi5; omega

end DarkSnail.WeightSpaceSurgery
