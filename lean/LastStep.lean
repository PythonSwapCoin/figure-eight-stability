/-
HOW LONG DOES A NUDGED FIGURE-EIGHT STAY TOGETHER?   The last step of the proof, checked by Lean 4 with Mathlib.

What Lean checks.  Theorems `sixteen_billion_years` (nudges in any direction), `forty_billion_years` (only one body is moved) and
`plane_without_spin` at the end of this file:
  IF the bounds that were computed by the programs hold (they are written out in `InputAny`, `InputOne` and `InputPlane`),
  THEN three equal bodies that start next to the figure-eight move by Newton's law without collision and stay next to it, at
  every instant, for the claimed time, in the future and in the past.
What Lean does not check.  The computed bounds themselves.  They were proved with rigorous error bounds by the programs in
  `src/` and `src3d/`; here they are assumptions.  The exponential bound (Theorem 1 of the paper) is not treated at all.
What is assumed besides the bounds (all of it is shown in the paper, not here):
  * the motion exists from one crossing to the next as long as the bounds hold, and between two neighbouring crossings it obeys
    Newton's equations without collision and is near the figure-eight (`Chain.between`).  What Lean adds is that the bounds never
    fail during the claimed time, so that these pieces cover every instant;
  * `|L|` is the same at all crossings, and time reversal acts on the coordinates of a crossing by the formula `reversed`;
  * the figure-eight `e` is some solution of Newton's equations with its centre of mass at the origin.  Lean is not told its
    starting values; they enter only through the computed bounds.
The numbers for the way out and for the shortest time between two crossings already contain the change back from the rescaled
energy; this conversion is done in `make_numbers.py`.

Units: `G = 1`, masses `1`.  For three Suns and the astronomical unit as unit of length one year is `2π` units of time.
A crossing is an instant, close to one at which the three bodies of the figure-eight are in line, at which the motion passes the
section (Sections 2 and 9 of the paper); one lap is six crossings.
-/
import Mathlib.Tactic
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.Complex.Basic
import Mathlib.Analysis.Real.Pi.Bounds

namespace FigureEight

open Finset

/-! ## 1. A quantity that changes little per step changes little in many steps -/

/-- If `J` changes by at most `δ` per step as long as the points stay in the set `S`, then after `n` steps in `S`
it has changed by at most `n * δ`. -/
theorem change_after {X : Type*} (J : X → ℝ) (S : Set X) (δ : ℝ) (u : ℕ → X)
    (step : ∀ n, u n ∈ S → |J (u (n + 1)) - J (u n)| ≤ δ) (n : ℕ) (hS : ∀ m < n, u m ∈ S) :
    |J (u n) - J (u 0)| ≤ n * δ := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h1 := ih fun m hm => hS m (by omega)
    have h2 := step n (hS n (by omega))
    have h3 := abs_add_le (J (u (n + 1)) - J (u n)) (J (u n) - J (u 0))
    have h4 : J (u (n + 1)) - J (u n) + (J (u n) - J (u 0)) = J (u (n + 1)) - J (u 0) := by ring
    rw [h4] at h3
    push_cast
    linarith

/-! ## 2. Nudges in the plane without spin (Lemma 7) -/

section Plane

variable {E : Type*} [NormedAddCommGroup E]

/-- The computed bounds for the map `G` from one crossing to the next and for the approximate integral `J`,
on the ball of radius `R`:  `c d` bounds the part of degree `d` of `J` on the unit sphere, `δ` the change of `J` per step,
`R₁` the size of `G z`. -/
structure PlaneBounds (G : E → E) (J : E → ℝ) (k : ℕ) (c : ℕ → ℝ) (R R₁ δ : ℝ) : Prop where
  change : ∀ z, ‖z‖ ≤ R → |J (G z) - J z| ≤ δ
  size : ∀ z, ‖z‖ ≤ R → ‖G z‖ ≤ R₁
  near : ∀ z, ‖z‖ ≤ R₁ → |J z - ‖z‖ ^ 2| ≤ ∑ d ∈ Icc 3 k, c d * ‖z‖ ^ d

/-- `ρ² - ∑ c_d ρ^d` is increasing between `R` and `R₁` if the coefficients are small. -/
theorem increasing (k : ℕ) (c : ℕ → ℝ) (hc : ∀ d, 0 ≤ c d) {R R₁ ρ : ℝ} (hR : 0 < R) (h1 : R < ρ) (h2 : ρ ≤ R₁)
    (slope : ∑ d ∈ Icc 3 k, d * c d * R₁ ^ (d - 1) ≤ R) :
    R ^ 2 - ∑ d ∈ Icc 3 k, c d * R ^ d < ρ ^ 2 - ∑ d ∈ Icc 3 k, c d * ρ ^ d := by
  have hρ : 0 < ρ := hR.trans h1
  have term : ∀ d ∈ Icc 3 k, c d * ρ ^ d - c d * R ^ d ≤ (d * c d * R₁ ^ (d - 1)) * (ρ - R) := by
    intro d _
    have e : ρ ^ d - R ^ d ≤ d * ρ ^ (d - 1) * (ρ - R) := by
      have g := (Commute.all ρ R).mul_geom_sum₂ d
      have b : ∑ i ∈ range d, ρ ^ i * R ^ (d - 1 - i) ≤ ∑ _i ∈ range d, ρ ^ (d - 1) := by
        refine sum_le_sum fun i hi => ?_
        have hi' : i ≤ d - 1 := by have := mem_range.mp hi; omega
        calc ρ ^ i * R ^ (d - 1 - i) ≤ ρ ^ i * ρ ^ (d - 1 - i) := by gcongr
          _ = ρ ^ (d - 1) := by rw [← pow_add]; congr 1; omega
      rw [sum_const, card_range, nsmul_eq_mul] at b
      have p : 0 ≤ ρ - R := by linarith
      calc ρ ^ d - R ^ d = (ρ - R) * ∑ i ∈ range d, ρ ^ i * R ^ (d - 1 - i) := g.symm
        _ ≤ (ρ - R) * (d * ρ ^ (d - 1)) := by gcongr
        _ = d * ρ ^ (d - 1) * (ρ - R) := by ring
    have m : ρ ^ (d - 1) ≤ R₁ ^ (d - 1) := by gcongr
    have p : 0 ≤ ρ - R := by linarith
    calc c d * ρ ^ d - c d * R ^ d = c d * (ρ ^ d - R ^ d) := by ring
      _ ≤ c d * (d * ρ ^ (d - 1) * (ρ - R)) := by gcongr; exact hc d
      _ ≤ c d * (d * R₁ ^ (d - 1) * (ρ - R)) := by gcongr; exact hc d
      _ = _ := by ring
  have s := sum_le_sum term
  rw [← sum_mul, sum_sub_distrib] at s
  have t : (∑ d ∈ Icc 3 k, d * c d * R₁ ^ (d - 1)) * (ρ - R) ≤ R * (ρ - R) := by
    have p : 0 ≤ ρ - R := by linarith
    gcongr
  nlinarith

/-- Lemma 7: a point that starts in the ball of radius `r` stays in the ball of radius `R` for `N` steps. -/
theorem stays_plane {G : E → E} {J : E → ℝ} {k : ℕ} {c : ℕ → ℝ} {R R₁ δ r : ℝ} (B : PlaneBounds G J k c R R₁ δ)
    (hc : ∀ d, 0 ≤ c d) (hr : 0 ≤ r) (hrR : r < R) (hδ : 0 ≤ δ)
    (slope : ∑ d ∈ Icc 3 k, d * c d * R₁ ^ (d - 1) ≤ R) (N : ℕ)
    (room : N * δ ≤ R ^ 2 - r ^ 2 - ∑ d ∈ Icc 3 k, c d * (R ^ d + r ^ d))
    (z : ℕ → E) (next : ∀ n, ‖z n‖ ≤ R → z (n + 1) = G (z n)) (start : ‖z 0‖ ≤ r) :
    ∀ n ≤ N, ‖z n‖ ≤ R := by
  have hR : 0 < R := lt_of_le_of_lt hr hrR
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro hn
    rcases Nat.eq_zero_or_pos n with rfl | hpos
    · linarith
    · by_contra far
      rw [not_le] at far
      obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
      have inS : ∀ j < m + 1, z j ∈ {x : E | ‖x‖ ≤ R} := fun j hj => ih j hj (by omega)
      have total := change_after J {x : E | ‖x‖ ≤ R} δ z
        (fun j hj => by rw [next j hj]; exact B.change _ hj) (m + 1) inS
      have hm : ‖z m‖ ≤ R := inS m (by omega)
      have big : ‖z (m + 1)‖ ≤ R₁ := by rw [next m hm]; exact B.size _ hm
      have now := B.near _ big
      have first := B.near (z 0) (by linarith)
      have inc := increasing k c hc hR far big slope
      have small : ∑ d ∈ Icc 3 k, c d * ‖z 0‖ ^ d ≤ ∑ d ∈ Icc 3 k, c d * r ^ d := by
        refine sum_le_sum fun d _ => ?_
        have := hc d
        gcongr
      have sq : ‖z 0‖ ^ 2 ≤ r ^ 2 := by gcongr
      have split : ∑ d ∈ Icc 3 k, c d * (R ^ d + r ^ d) = ∑ d ∈ Icc 3 k, c d * R ^ d + ∑ d ∈ Icc 3 k, c d * r ^ d := by
        rw [← sum_add_distrib]; exact sum_congr rfl fun d _ => by ring
      have time : ((m + 1 : ℕ) : ℝ) * δ ≤ N * δ := by gcongr
      rw [abs_le] at total now first
      rw [split] at room
      linarith [total.1, total.2, now.1, now.2, first.1, first.2]

end Plane

/-! ## 3. Nudges in any direction (Lemma 15) -/

/-- The coordinates of a crossing: two complex numbers and the spin vector. -/
structure State where
  z1 : ℂ
  z2 : ℂ
  spin : EuclideanSpace ℝ (Fin 3)

/-- The set `|z1| ≤ a`, `|z2| ≤ b`, `|spin| ≤ s`, called `D(a, b, s)` in the paper. -/
def D (a b s : ℝ) : Set State := {u | ‖u.z1‖ ≤ a ∧ ‖u.z2‖ ≤ b ∧ ‖u.spin‖ ≤ s}

/-- The numbers that belong to one size of the nudge. -/
structure Numbers where
  (r1 r2 s0 : ℝ)            -- bounds at the start
  (R1 R2 s : ℝ)             -- bounds that are never left
  (κ g1 g2 : ℝ)             -- spin against its coordinates; growth of `z1`, `z2` in one step
  (δ1 δ2 : ℝ)               -- change of the two approximate integrals per step
  (h1 h2 k1 k2 : ℝ)         -- the integrals against `|z1|²`, `|z2|²`, at the start and later

/-- The computed bounds (a), (b), (c) of Lemma 15, for the map `G` from one crossing to the next, the approximate
integrals `J1`, `J2`, and the length `L` of the angular momentum, which is conserved. -/
structure SpaceBounds (G : State → State) (J1 J2 L : State → ℝ) (q : Numbers) : Prop where
  change1 : ∀ u ∈ D q.R1 q.R2 q.s, |J1 (G u) - J1 u| ≤ q.δ1
  change2 : ∀ u ∈ D q.R1 q.R2 q.s, |J2 (G u) - J2 u| ≤ q.δ2
  size1 : ∀ u ∈ D q.R1 q.R2 q.s, ‖(G u).z1‖ ≤ q.g1 * q.R1
  size2 : ∀ u ∈ D q.R1 q.R2 q.s, ‖(G u).z2‖ ≤ q.g2 * q.R2
  sizeS : ∀ u ∈ D q.R1 q.R2 q.s, ∀ i, |(G u).spin i| ≤ 1.1 * q.s
  start1 : ∀ u ∈ D q.r1 q.r2 q.s, |J1 u - ‖u.z1‖ ^ 2| ≤ q.h1
  start2 : ∀ u ∈ D q.r1 q.r2 q.s, |J2 u - ‖u.z2‖ ^ 2| ≤ q.h2
  later1 : ∀ u ∈ D (q.g1 * q.R1) (q.g2 * q.R2) q.s, |J1 u - ‖u.z1‖ ^ 2| ≤ q.k1
  later2 : ∀ u ∈ D (q.g1 * q.R1) (q.g2 * q.R2) q.s, |J2 u - ‖u.z2‖ ^ 2| ≤ q.k2
  spin : ∀ u : State, ‖u.z1‖ ≤ 1.1 * q.R1 → ‖u.z2‖ ≤ 1.1 * q.R2 → (∀ i, |u.spin i| ≤ 1.1 * q.s) →
    |L u - ‖u.spin‖| ≤ q.κ * ‖u.spin‖
  conserved : ∀ u ∈ D q.R1 q.R2 q.s, L (G u) = L u

/-- The conditions on the numbers alone; `N` is the number of steps. -/
structure Numbers.Good (q : Numbers) (N : ℕ) : Prop where
  r1 : 0 ≤ q.r1 ∧ q.r1 ≤ q.R1
  r2 : 0 ≤ q.r2 ∧ q.r2 ≤ q.R2
  s0 : 0 ≤ q.s0 ∧ q.s0 ≤ q.s
  κ : 0 ≤ q.κ ∧ q.κ < 1
  g1 : q.g1 ≤ 1.1
  g2 : q.g2 ≤ 1.1
  δ1 : 0 ≤ q.δ1
  δ2 : 0 ≤ q.δ2
  spin : q.s0 * (1 + q.κ) ≤ q.s * (1 - q.κ)
  room1 : N * q.δ1 ≤ q.R1 ^ 2 - q.r1 ^ 2 - q.h1 - q.k1
  room2 : N * q.δ2 ≤ q.R2 ^ 2 - q.r2 ^ 2 - q.h2 - q.k2

/-- Lemma 15: a motion that starts in `D(r1, r2, s0)` is in `D(R1, R2, s)` at the next `N` crossings. -/
theorem stays_space {G : State → State} {J1 J2 L : State → ℝ} {q : Numbers} (B : SpaceBounds G J1 J2 L q) {N : ℕ}
    (Q : q.Good N) (u : ℕ → State) (next : ∀ n, u n ∈ D q.R1 q.R2 q.s → u (n + 1) = G (u n))
    (start : u 0 ∈ D q.r1 q.r2 q.s0) : ∀ n ≤ N, u n ∈ D q.R1 q.R2 q.s := by
  obtain ⟨a1, a2, a3⟩ := start
  have ⟨p1, p1'⟩ := Q.r1
  have ⟨p2, p2'⟩ := Q.r2
  have ⟨p3, p3'⟩ := Q.s0
  have ⟨c0, c1⟩ := Q.κ
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro hn
    rcases Nat.eq_zero_or_pos n with rfl | hpos
    · exact ⟨a1.trans p1', a2.trans p2', a3.trans p3'⟩
    obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    have inS : ∀ j < m + 1, u j ∈ D q.R1 q.R2 q.s := fun j hj => ih j hj (by omega)
    have t1 := change_after J1 (D q.R1 q.R2 q.s) q.δ1 u (fun j hj => by rw [next j hj]; exact B.change1 _ hj) (m + 1) inS
    have t2 := change_after J2 (D q.R1 q.R2 q.s) q.δ2 u (fun j hj => by rw [next j hj]; exact B.change2 _ hj) (m + 1) inS
    have t3 := change_after L (D q.R1 q.R2 q.s) 0 u (fun j hj => by rw [next j hj, B.conserved _ hj]; simp) (m + 1) inS
    have hm := inS m (by omega)
    have b1 := B.size1 _ hm
    have b2 := B.size2 _ hm
    have b3 := B.sizeS _ hm
    rw [← next m hm] at b1 b2 b3
    -- the spin: its length `L` is conserved, and `L` is close to the length of the spin coordinates
    have g1 : q.g1 * q.R1 ≤ 1.1 * q.R1 := mul_le_mul_of_nonneg_right Q.g1 (p1.trans p1')
    have g2 : q.g2 * q.R2 ≤ 1.1 * q.R2 := mul_le_mul_of_nonneg_right Q.g2 (p2.trans p2')
    have e1 := B.spin (u (m + 1)) (b1.trans g1) (b2.trans g2) b3
    have e0 := B.spin (u 0) (by linarith) (by linarith) (fun i => by
      have := PiLp.norm_apply_le (u 0).spin i
      rw [Real.norm_eq_abs] at this
      linarith)
    rw [mul_zero] at t3
    rw [abs_le] at t1 t2 t3 e0 e1
    have k0 : q.κ * ‖(u 0).spin‖ ≤ q.κ * q.s0 := mul_le_mul_of_nonneg_left a3 c0
    have c3 : ‖(u (m + 1)).spin‖ ≤ q.s := by
      have h : ‖(u (m + 1)).spin‖ * (1 - q.κ) ≤ q.s * (1 - q.κ) := by linarith [Q.spin, t3.1, t3.2, e0.1, e0.2, e1.1, e1.2]
      exact le_of_mul_le_mul_right h (by linarith)
    -- the two approximate integrals have not changed enough for the motion to leave
    have now1 := B.later1 _ ⟨b1, b2, c3⟩
    have now2 := B.later2 _ ⟨b1, b2, c3⟩
    have first1 := B.start1 (u 0) ⟨a1, a2, a3.trans p3'⟩
    have first2 := B.start2 (u 0) ⟨a1, a2, a3.trans p3'⟩
    rw [abs_le] at now1 now2 first1 first2
    have n1 : ((m + 1 : ℕ) : ℝ) * q.δ1 ≤ N * q.δ1 := mul_le_mul_of_nonneg_right (by exact_mod_cast hn) Q.δ1
    have n2 : ((m + 1 : ℕ) : ℝ) * q.δ2 ≤ N * q.δ2 := mul_le_mul_of_nonneg_right (by exact_mod_cast hn) Q.δ2
    have q1 : ‖(u 0).z1‖ ^ 2 ≤ q.r1 ^ 2 := by gcongr
    have q2 : ‖(u 0).z2‖ ^ 2 ≤ q.r2 ^ 2 := by gcongr
    refine ⟨?_, ?_, c3⟩
    · exact le_of_sq_le_sq (by linarith [Q.room1, t1.1, t1.2, now1.1, now1.2, first1.1, first1.2]) (p1.trans p1')
    · exact le_of_sq_le_sq (by linarith [Q.room2, t2.1, t2.2, now2.1, now2.2, first2.1, first2.2]) (p2.trans p2')

/-! ## 4. Backwards in time, and between the crossings -/

/-- The crossings of one motion: `u n` are the coordinates of crossing number `n` and `time n` is its instant; number `0` is
the crossing nearest to the nudge.  `G` leads from one crossing to the next, `rev` reverses the direction of time.
`good t` is what we want to know about the instant `t`.  All conditions are required only while `u n` is in the set `O` on
which the bounds were computed; what happens after the motion has left `O` is left open. -/
structure Chain {X : Type*} (G rev : X → X) (A O : Set X) (good : ℝ → Prop) (step : ℝ) where
  u : ℤ → X
  time : ℤ → ℝ
  first : u 0 ∈ A
  next : ∀ n, u n ∈ O → u (n + 1) = G (u n)
  prev : ∀ n, u n ∈ O → rev (u (n - 1)) = G (rev (u n))
  pace : ∀ n, u n ∈ O → step ≤ time (n + 1) - time n ∧ step ≤ time n - time (n - 1)
  between : ∀ n, u n ∈ O → ∀ t ∈ Set.Icc (time (n - 1)) (time (n + 1)), good t

/-- Every instant between the crossings number `-N` and `N` lies next to one of these crossings. -/
theorem near_a_crossing {time : ℤ → ℝ} (N : ℕ) {t : ℝ} (ht : t ∈ Set.Icc (time (-N)) (time N))
    (order : ∀ n : ℤ, |n| ≤ N → time (n - 1) ≤ time n ∧ time n ≤ time (n + 1)) :
    ∃ n : ℤ, |n| ≤ N ∧ t ∈ Set.Icc (time (n - 1)) (time (n + 1)) := by
  induction N with
  | zero =>
    have h0 := order 0 (by simp)
    have h1 : time 0 ≤ t := by simpa using ht.1
    have h2 : t ≤ time 0 := by simpa using ht.2
    exact ⟨0, by simp, h0.1.trans h1, h2.trans h0.2⟩
  | succ N ih =>
    push_cast at ht order
    by_cases a : t < time (-N)
    · have h := order (-N) (by simp)
      refine ⟨-N, by simp, ?_, a.le.trans h.2⟩
      have := ht.1
      rwa [show (-(N + 1) : ℤ) = -N - 1 by ring] at this
    by_cases b : time N < t
    · have h := order N (by simp)
      exact ⟨N, by simp, h.1.trans b.le, ht.2⟩
    obtain ⟨n, h, h'⟩ := ih ⟨not_lt.mp a, not_lt.mp b⟩ fun n hn => order n (hn.trans (by linarith))
    exact ⟨n, h.trans (by push_cast; linarith), h'⟩

/-- If no motion that starts in `A` leaves `S` during `N` steps, then `good` holds at all instants during `N` steps after the
first crossing and during `N` steps before it. -/
theorem all_times {X : Type*} {G rev : X → X} {A S O : Set X} {good : ℝ → Prop} {step : ℝ} (N : ℕ)
    (stays : ∀ u : ℕ → X, (∀ n, u n ∈ S → u (n + 1) = G (u n)) → u 0 ∈ A → ∀ n ≤ N, u n ∈ S)
    (symA : ∀ x ∈ A, rev x ∈ A) (symS : ∀ x, rev x ∈ S → x ∈ S) (sub : S ⊆ O) (pos : 0 ≤ step)
    (C : Chain G rev A O good step) : ∀ t, |t - C.time 0| ≤ N * step → good t := by
  have after : ∀ n : ℕ, n ≤ N → C.u n ∈ S :=
    stays (fun n => C.u n) (fun n hn => by have := C.next n (sub hn); push_cast; exact this) (by simpa using C.first)
  have before : ∀ n : ℕ, n ≤ N → C.u (-n) ∈ S := fun n hn => symS _ <|
    stays (fun n => rev (C.u (-n))) (fun n hn => by
      have := C.prev (-n) (sub (symS _ hn))
      rw [← this]
      congr 2
      push_cast
      ring) (by simpa using symA _ C.first) n hn
  have inO : ∀ n : ℤ, |n| ≤ N → C.u n ∈ O := by
    intro n hn
    obtain ⟨m, rfl | rfl⟩ := n.eq_nat_or_neg
    · exact sub (after m (by simpa using hn))
    · exact sub (before m (by simpa using hn))
  have later : ∀ n : ℕ, n ≤ N → n * step ≤ C.time n - C.time 0 := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      intro hn
      have h1 := ih (by omega)
      have h2 := (C.pace n (sub (after n (by omega)))).1
      push_cast
      linarith
  have earlier : ∀ n : ℕ, n ≤ N → n * step ≤ C.time 0 - C.time (-n) := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      intro hn
      have h1 := ih (by omega)
      have h2 := (C.pace (-n) (sub (before n (by omega)))).2
      push_cast
      rw [show (-(n + 1) : ℤ) = -n - 1 by ring]
      linarith
  intro t ht
  rw [abs_le] at ht
  have h1 := later N le_rfl
  have h2 := earlier N le_rfl
  obtain ⟨n, hn, h⟩ := near_a_crossing (time := C.time) N (t := t) ⟨by linarith, by linarith⟩ fun n hn => by
    have := C.pace n (inO n hn)
    exact ⟨by linarith, by linarith⟩
  exact C.between n (inO n hn) t h

/-- Reversing all velocities and exchanging two bodies, in the coordinates of a crossing (Section 9.1). -/
noncomputable def reversed (c1 c2 : ℂ) (u : State) : State :=
  ⟨c1 * (starRingEnd ℂ) u.z1, c2 * (starRingEnd ℂ) u.z2, !₂[u.spin 0, u.spin 1, -u.spin 2]⟩

theorem reversed_mem {c1 c2 : ℂ} (h1 : ‖c1‖ = 1) (h2 : ‖c2‖ = 1) (a b s : ℝ) (u : State) :
    reversed c1 c2 u ∈ D a b s ↔ u ∈ D a b s := by
  have e : ‖(!₂[u.spin 0, u.spin 1, -u.spin 2] : EuclideanSpace ℝ (Fin 3))‖ = ‖u.spin‖ := by
    simp [EuclideanSpace.norm_eq, Fin.sum_univ_three]
  simp [D, reversed, h1, h2, e]

/-! ## 5. Newton's equations, and what "next to the figure-eight" means -/

section Bodies

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- At the instant `t` the three bodies are apart and obey Newton's law; `x` are the positions and `v` the velocities. -/
structure NewtonAt (x v : ℝ → Fin 3 → V) (t : ℝ) : Prop where
  apart : ∀ i j, i ≠ j → x t i ≠ x t j
  velocity : ∀ i, HasDerivAt (fun τ => x τ i) (v t i) t
  force : ∀ i, HasDerivAt (fun τ => v τ i) (∑ j ∈ univ.erase i, (‖x t j - x t i‖ ^ 3)⁻¹ • (x t j - x t i)) t

/-- At the instant `t`, in the frame of the centre of mass, all three bodies are within the distance `r` of the places that they
have on the figure-eight `e` at one common phase `φ`, up to a rotation `A` of the whole picture and a change of its scale by at
most the fraction `σ`. -/
def Near (e : ℝ → Fin 3 → V) (r σ : ℝ) (x : ℝ → Fin 3 → V) (t : ℝ) : Prop :=
  ∃ (φ μ : ℝ) (A : V ≃ₗᵢ[ℝ] V), LinearMap.det (A.toLinearEquiv : V →ₗ[ℝ] V) = 1 ∧ |μ - 1| ≤ σ ∧
    ∀ i, ‖x t i - (3 : ℝ)⁻¹ • ∑ j, x t j - μ • A (e φ i)‖ ≤ r

/-- Positions `x₀` and velocities `v₀` that differ from the figure-eight, at some phase, by vectors of length at most `ε`. -/
def Nudged (e e' : ℝ → Fin 3 → V) (ε : ℝ) (x₀ v₀ : Fin 3 → V) : Prop :=
  ∃ φ, ∀ i, ‖x₀ i - e φ i‖ ≤ ε ∧ ‖v₀ i - e' φ i‖ ≤ ε

/-- Only the body `k` is moved, by at most `ε`; the two others are in their places and no velocity is changed. -/
def OneMoved (e e' : ℝ → Fin 3 → V) (ε : ℝ) (x₀ v₀ : Fin 3 → V) : Prop :=
  ∃ φ k, ‖x₀ k - e φ k‖ ≤ ε ∧ (∀ i, i ≠ k → x₀ i = e φ i) ∧ ∀ i, v₀ i = e' φ i

end Bodies

/-! ## 6. The computed numbers -/

-- BEGIN NUMBERS (written by make_numbers.py from the result files of the programs; rounded in the safe direction)

/-- The numbers for nudges of size `ε`, one structure for each row of Table 6 of the paper. -/
noncomputable def nudge (ε : ℝ) (R1 R2 s κ g1 g2 δ1 δ2 h1 h2 k1 k2 : ℝ) : Numbers :=
  { r1 := 8.93 * ε, r2 := 7.08 * ε, s0 := 5.115 * ε, R1, R2, s, κ, g1, g2, δ1, δ2, h1, h2, k1, k2 }

noncomputable def nudge50 : Numbers :=
  nudge 5e-5 0.0005492 0.00050977 0.000257516 0.0034393 1.0074 1.0091 2.08059e-20 2.63846e-20 1.70586e-9 3.41109e-9 3.25656e-9 8.73065e-9
/-- Table 6, row `ε = 5e-5`: 7.73e+11 laps. -/
theorem good50 : nudge50.Good (6 * 773000000000) := by
  constructor <;> norm_num [nudge50, nudge]

noncomputable def nudge100 : Numbers :=
  nudge 0.0001 0.0010895 0.0010904 0.00051859 0.00688246 1.0156 1.0177 9.66527e-20 1.61729e-19 1.37614e-8 2.77612e-8 2.79876e-8 8.54279e-8
/-- Table 6, row `ε = 0.0001`: 5.92e+11 laps. -/
theorem good100 : nudge100.Good (6 * 592000000000) := by
  constructor <;> norm_num [nudge100, nudge]

noncomputable def nudge140 : Numbers :=
  nudge 0.00014 0.0013628 0.0014571 0.000730041 0.00963985 1.0213 1.0238 2.38047e-19 1.10377e-18 3.80168e-8 7.72426e-8 6.26798e-8 2.08293e-7
/-- Table 6, row `ε = 0.00014`: 1.29e+11 laps. -/
theorem good140 : nudge140.Good (6 * 129000000000) := by
  constructor <;> norm_num [nudge140, nudge]

noncomputable def nudge160 : Numbers :=
  nudge 0.00016 0.0015146 0.0016086 0.000836638 0.0110196 1.0239 1.0272 4.77813e-19 4.95516e-18 5.69408e-8 1.16112e-7 8.77007e-8 2.87772e-7
/-- Table 6, row `ε = 0.00016`: 3.02e+10 laps. -/
theorem good160 : nudge160.Good (6 * 30200000000) := by
  constructor <;> norm_num [nudge160, nudge]

noncomputable def nudgeMain : Numbers :=
  nudge 0.000168 0.0015753 0.0016653 0.000879441 0.0115716 1.0249 1.0286 6.55526e-19 9.08651e-18 6.60058e-8 1.34793e-7 9.91767e-8 3.22955e-7

/-- 1.652E+10 laps; one lap is six crossings. -/
def lapsMain : ℕ := 6 * 16520000000

/-- Table 6, last row. -/
theorem goodMain : nudgeMain.Good lapsMain := by
  constructor <;> norm_num [nudgeMain, nudge, lapsMain]

-- Proposition 16 for `ε = 0.000168`: way in, way out, distance, change of scale, shortest time between two crossings
noncomputable def epsAny : ℝ := 0.000168
noncomputable def inAny1 : ℝ := 0.00150024
noncomputable def inAny2 : ℝ := 0.0011844
noncomputable def inAnyS : ℝ := 0.00085848
noncomputable def outAny1 : ℝ := 0.00159
noncomputable def outAny2 : ℝ := 0.00169
noncomputable def outAnyS : ℝ := 0.00089
noncomputable def stayAny : ℝ := 0.0136
noncomputable def scaleAny : ℝ := 0.0019
noncomputable def stepAny : ℝ := 1.0398

/-- The numbers for one body moved by at most `5.97e-4`, the two others and all velocities unchanged (Corollary 17 of the paper). -/
noncomputable def nudgeOne : Numbers :=
  { r1 := 0.00149847, r2 := 0.001179075, s0 := 0.00076416, R1 := 0.0015884, R2 := 0.0015918, s := 0.000782029, κ := 0.0115563, g1 := 1.023, g2 := 1.0266, δ1 := 4.09064e-19, δ2 := 2.98312e-18, h1 := 6.1031e-8, h2 := 1.2578e-7, k1 := 9.04726e-8, k2 := 2.78583e-7 }

/-- 4.13e+10 laps. -/
def lapsOne : ℕ := 6 * 41300000000

theorem goodOne : nudgeOne.Good lapsOne := by
  constructor <;> norm_num [nudgeOne, lapsOne]

noncomputable def epsOne : ℝ := 0.000597
noncomputable def inOne1 : ℝ := 0.001496679
noncomputable def inOne2 : ℝ := 0.001176687
noncomputable def inOneS : ℝ := 0.000761175

/-- `c_d`: bound of the part of degree `d` of the approximate integral on the unit sphere. -/
noncomputable def coeffPlane : ℕ → ℝ
  | 3 => 45.622
  | 4 => 231.3
  | 5 => 5356.2
  | 6 => 70425
  | 7 => 4376400
  | 8 => 1.0693e8
  | 9 => 1.2047e10
  | 10 => 4.5079e11
  | 11 => 6.6032e13
  | 12 => 3.2922e15
  | 13 => 5.7247e17
  | 14 => 3.5548e19
  | 15 => 7.098e21
  | 16 => 5.2649e23
  | _ => 0

def orderPlane : ℕ := 16
noncomputable def epsPlane : ℝ := 0.00025
noncomputable def inPlane : ℝ := 0.0023275
noncomputable def radiusPlane : ℝ := 0.0028
noncomputable def sizePlane : ℝ := 0.0029964
noncomputable def deltaPlane : ℝ := 4.9618e-19
noncomputable def stayPlane : ℝ := 0.0111
noncomputable def scalePlane : ℝ := 0.003
noncomputable def stepPlane : ℝ := 1.0369

/-- 1.8e+11 laps. -/
def lapsPlane : ℕ := 6 * 180000000000

theorem coeff_nonneg : ∀ d, 0 ≤ coeffPlane d := by
  intro d
  unfold coeffPlane
  split <;> norm_num

theorem slopePlane : ∑ d ∈ Icc 3 orderPlane, d * coeffPlane d * sizePlane ^ (d - 1) ≤ radiusPlane := by
  norm_num [orderPlane, coeffPlane, Finset.sum_Icc_succ_top, sizePlane, radiusPlane]

theorem roomPlane : lapsPlane * deltaPlane ≤ radiusPlane ^ 2 - inPlane ^ 2 - ∑ d ∈ Icc 3 orderPlane, coeffPlane d * (radiusPlane ^ d + inPlane ^ d) := by
  norm_num [orderPlane, coeffPlane, Finset.sum_Icc_succ_top, lapsPlane, deltaPlane, radiusPlane, inPlane]

-- END NUMBERS

/-! ## 7. The theorems -/

/-- INPUT for nudges in any direction.  `e`, `e'`: positions and velocities on the figure-eight, a solution of Newton's equations
(`orbit`) with its centre of mass at the origin (`centred`).  `bounds` are the hypotheses (a), (b), (c) of Lemma 15 and the
conservation of `|L|`.  `motion` is Proposition 16 of the paper: the way in (first crossing), the steps from crossing to crossing
and their reversal in time, the way out (`Near`), and the shortest time between two crossings. -/
structure InputAny (e e' : ℝ → Fin 3 → EuclideanSpace ℝ (Fin 3)) where
  orbit : ∀ φ, NewtonAt e e' φ
  centred : ∀ φ, ∑ i, e φ i = 0
  G : State → State
  (J1 J2 L : State → ℝ)
  (c1 c2 : ℂ)
  unit1 : ‖c1‖ = 1
  unit2 : ‖c2‖ = 1
  bounds : SpaceBounds G J1 J2 L nudgeMain
  motion : ∀ x₀ v₀, Nudged e e' epsAny x₀ v₀ → ∃ x v : ℝ → Fin 3 → EuclideanSpace ℝ (Fin 3), x 0 = x₀ ∧ v 0 = v₀ ∧
    ∃ C : Chain G (reversed c1 c2) (D inAny1 inAny2 inAnyS) (D outAny1 outAny2 outAnyS)
      (fun t => NewtonAt x v t ∧ Near e stayAny scaleAny x t) stepAny, |C.time 0| ≤ 0.6

/-- **Theorem 4 (any small nudge), in years.**  Displace each body and change its velocity, in any direction, by at most `1.68e-4`
(25 130 km and 5.0 m/s for three Suns and one astronomical unit).  Then for 16.4 billion years, in the future and in the past,
the bodies move by Newton's law without collision and stay within `0.0136` of the figure-eight.  (`x`, `v` is *the* motion with
these starting values: solutions of Newton's equations without collision are unique.) -/
theorem sixteen_billion_years {e e' : ℝ → Fin 3 → EuclideanSpace ℝ (Fin 3)} (K : InputAny e e')
    (x₀ v₀ : Fin 3 → EuclideanSpace ℝ (Fin 3)) (nudged : Nudged e e' 1.68e-4 x₀ v₀) :
    ∃ x v : ℝ → Fin 3 → EuclideanSpace ℝ (Fin 3), x 0 = x₀ ∧ v 0 = v₀ ∧
      ∀ t, |t| ≤ 16.4e9 * (2 * Real.pi) → NewtonAt x v t ∧ Near e 0.0136 0.0019 x t := by
  obtain ⟨x, v, hx, hv, C, hC⟩ := K.motion x₀ v₀ (by simpa only [epsAny] using nudged)
  refine ⟨x, v, hx, hv, fun t ht => ?_⟩
  have key := all_times (S := D nudgeMain.R1 nudgeMain.R2 nudgeMain.s) lapsMain
    (fun u next first => stays_space K.bounds goodMain u next (by
      obtain ⟨a, b, c⟩ := first
      exact ⟨a.trans (by norm_num [inAny1, nudgeMain, nudge]), b.trans (by norm_num [inAny2, nudgeMain, nudge]), c.trans (by norm_num [inAnyS, nudgeMain, nudge])⟩))
    (fun x hx => (reversed_mem K.unit1 K.unit2 _ _ _ x).mpr hx) (fun x hx => (reversed_mem K.unit1 K.unit2 _ _ _ x).mp hx)
    (fun u hu => by
      obtain ⟨a, b, c⟩ := hu
      exact ⟨a.trans (by norm_num [outAny1, nudgeMain, nudge]), b.trans (by norm_num [outAny2, nudgeMain, nudge]),
        c.trans (by norm_num [outAnyS, nudgeMain, nudge])⟩)
    (by norm_num [stepAny]) C t (by
      have p := Real.pi_lt_d4
      have h := abs_sub t (C.time 0)
      have n : (16.4e9 * (2 * 3.1416) + 0.6 : ℝ) ≤ lapsMain * stepAny := by norm_num [lapsMain, stepAny]
      linarith)
  simpa only [stayAny, scaleAny] using key

/-- INPUT for the case that only one body is moved: the same list as `InputAny`, with the numbers `nudgeOne`. -/
structure InputOne (e e' : ℝ → Fin 3 → EuclideanSpace ℝ (Fin 3)) where
  orbit : ∀ φ, NewtonAt e e' φ
  centred : ∀ φ, ∑ i, e φ i = 0
  G : State → State
  (J1 J2 L : State → ℝ)
  (c1 c2 : ℂ)
  unit1 : ‖c1‖ = 1
  unit2 : ‖c2‖ = 1
  bounds : SpaceBounds G J1 J2 L nudgeOne
  motion : ∀ x₀ v₀, OneMoved e e' epsOne x₀ v₀ → ∃ x v : ℝ → Fin 3 → EuclideanSpace ℝ (Fin 3), x 0 = x₀ ∧ v 0 = v₀ ∧
    ∃ C : Chain G (reversed c1 c2) (D inOne1 inOne2 inOneS) (D outAny1 outAny2 outAnyS)
      (fun t => NewtonAt x v t ∧ Near e stayAny scaleAny x t) stepAny, |C.time 0| ≤ 0.6

/-- **Corollary 17 (one body moved), in years.**  Move one of the three bodies, in any direction, by at most `5.97e-4` (89 300 km, seven
Earths side by side, for three Suns and one astronomical unit) and change nothing else.  Then the same holds for 40 billion years. -/
theorem forty_billion_years {e e' : ℝ → Fin 3 → EuclideanSpace ℝ (Fin 3)} (K : InputOne e e')
    (x₀ v₀ : Fin 3 → EuclideanSpace ℝ (Fin 3)) (moved : OneMoved e e' 5.97e-4 x₀ v₀) :
    ∃ x v : ℝ → Fin 3 → EuclideanSpace ℝ (Fin 3), x 0 = x₀ ∧ v 0 = v₀ ∧
      ∀ t, |t| ≤ 40e9 * (2 * Real.pi) → NewtonAt x v t ∧ Near e 0.0136 0.0019 x t := by
  obtain ⟨x, v, hx, hv, C, hC⟩ := K.motion x₀ v₀ (by simpa only [epsOne] using moved)
  refine ⟨x, v, hx, hv, fun t ht => ?_⟩
  have key := all_times (S := D nudgeOne.R1 nudgeOne.R2 nudgeOne.s) lapsOne
    (fun u next first => stays_space K.bounds goodOne u next (by
      obtain ⟨a, b, c⟩ := first
      exact ⟨a.trans (by norm_num [inOne1, nudgeOne]), b.trans (by norm_num [inOne2, nudgeOne]), c.trans (by norm_num [inOneS, nudgeOne])⟩))
    (fun x hx => (reversed_mem K.unit1 K.unit2 _ _ _ x).mpr hx) (fun x hx => (reversed_mem K.unit1 K.unit2 _ _ _ x).mp hx)
    (fun u hu => by
      obtain ⟨a, b, c⟩ := hu
      exact ⟨a.trans (by norm_num [outAny1, nudgeOne]), b.trans (by norm_num [outAny2, nudgeOne]),
        c.trans (by norm_num [outAnyS, nudgeOne])⟩)
    (by norm_num [stepAny]) C t (by
      have p := Real.pi_lt_d4
      have h := abs_sub t (C.time 0)
      have n : (40e9 * (2 * 3.1416) + 0.6 : ℝ) ≤ lapsOne * stepAny := by norm_num [lapsOne, stepAny]
      linarith)
  simpa only [stayAny, scaleAny] using key

/-- The angular momentum about the centre of mass, for motions in a plane. -/
noncomputable def planeSpin (x v : Fin 3 → EuclideanSpace ℝ (Fin 2)) : ℝ :=
  ∑ i, ((x i 0 - (∑ j, x j 0) / 3) * (v i 1 - (∑ j, v j 1) / 3) - (x i 1 - (∑ j, x j 1) / 3) * (v i 0 - (∑ j, v j 0) / 3))

/-- INPUT for nudges in the plane without spin: the hypotheses of Lemma 7 and Proposition 14 of the paper.  The coordinates of a
crossing are two complex numbers with `|z|² = |z1|² + |z2|²`. -/
structure InputPlane (e e' : ℝ → Fin 3 → EuclideanSpace ℝ (Fin 2)) where
  orbit : ∀ φ, NewtonAt e e' φ
  centred : ∀ φ, ∑ i, e φ i = 0
  G : EuclideanSpace ℂ (Fin 2) → EuclideanSpace ℂ (Fin 2)
  J : EuclideanSpace ℂ (Fin 2) → ℝ
  rev : EuclideanSpace ℂ (Fin 2) → EuclideanSpace ℂ (Fin 2)
  rev_norm : ∀ z, ‖rev z‖ = ‖z‖
  bounds : PlaneBounds G J orderPlane coeffPlane radiusPlane sizePlane deltaPlane
  motion : ∀ x₀ v₀, Nudged e e' epsPlane x₀ v₀ → planeSpin x₀ v₀ = 0 →
    ∃ x v : ℝ → Fin 3 → EuclideanSpace ℝ (Fin 2), x 0 = x₀ ∧ v 0 = v₀ ∧
    ∃ C : Chain G rev {z | ‖z‖ ≤ inPlane} {z | ‖z‖ ≤ radiusPlane}
      (fun t => NewtonAt x v t ∧ Near e stayPlane scalePlane x t) stepPlane, |C.time 0| ≤ 0.6

/-- **Theorem 5 (nudges in the plane without spin), in years.**  Displace each body and change its velocity by at most `2.5e-4` in the plane
of the motion, without giving the system angular momentum (37 300 km and 7.4 m/s for three Suns and one astronomical unit).
Then the same holds for 178 billion years, with the distance `0.0111`. -/
theorem plane_without_spin {e e' : ℝ → Fin 3 → EuclideanSpace ℝ (Fin 2)} (K : InputPlane e e')
    (x₀ v₀ : Fin 3 → EuclideanSpace ℝ (Fin 2)) (nudged : Nudged e e' 2.5e-4 x₀ v₀) (spinless : planeSpin x₀ v₀ = 0) :
    ∃ x v : ℝ → Fin 3 → EuclideanSpace ℝ (Fin 2), x 0 = x₀ ∧ v 0 = v₀ ∧
      ∀ t, |t| ≤ 178e9 * (2 * Real.pi) → NewtonAt x v t ∧ Near e 0.0111 0.003 x t := by
  obtain ⟨x, v, hx, hv, C, hC⟩ := K.motion x₀ v₀ (by simpa only [epsPlane] using nudged) spinless
  refine ⟨x, v, hx, hv, fun t ht => ?_⟩
  have key := all_times (S := {z | ‖z‖ ≤ radiusPlane}) lapsPlane
    (fun u next first => stays_plane K.bounds coeff_nonneg (r := inPlane) (by norm_num [inPlane]) (by norm_num [inPlane, radiusPlane])
      (by norm_num [deltaPlane]) slopePlane lapsPlane roomPlane u next first)
    (fun z hz => by simpa [K.rev_norm] using hz) (fun z hz => by simpa [K.rev_norm] using hz) (fun _ h => h) (by norm_num [stepPlane]) C t (by
      have p := Real.pi_lt_d4
      have h := abs_sub t (C.time 0)
      have n : (178e9 * (2 * 3.1416) + 0.6 : ℝ) ≤ lapsPlane * stepPlane := by norm_num [lapsPlane, stepPlane]
      linarith)
  simpa only [stayPlane, scalePlane] using key

/-! ## 8. A safeguard: the lists of bounds do not contradict themselves (the identity map satisfies them) -/

theorem spaceBounds_possible : ∃ G J1 J2 L, SpaceBounds G J1 J2 L nudgeMain := by
  refine ⟨id, fun u => ‖u.z1‖ ^ 2, fun u => ‖u.z2‖ ^ 2, fun u => ‖u.spin‖, ?_⟩
  constructor
  · intro u _; norm_num [nudgeMain, nudge]
  · intro u _; norm_num [nudgeMain, nudge]
  · intro u hu; exact hu.1.trans (by norm_num [nudgeMain, nudge])
  · intro u hu; exact hu.2.1.trans (by norm_num [nudgeMain, nudge])
  · intro u hu i
    have h := PiLp.norm_apply_le u.spin i
    rw [Real.norm_eq_abs] at h
    exact (h.trans hu.2.2).trans (by norm_num [nudgeMain, nudge])
  · intro u _; norm_num [nudgeMain, nudge]
  · intro u _; norm_num [nudgeMain, nudge]
  · intro u _; norm_num [nudgeMain, nudge]
  · intro u _; norm_num [nudgeMain, nudge]
  · intro u _ _ _
    rw [sub_self, abs_zero]
    exact mul_nonneg (by norm_num [nudgeMain, nudge]) (norm_nonneg _)
  · intro u _; rfl

theorem planeBounds_possible : ∃ (G : EuclideanSpace ℂ (Fin 2) → EuclideanSpace ℂ (Fin 2)) (J : EuclideanSpace ℂ (Fin 2) → ℝ),
    PlaneBounds G J orderPlane coeffPlane radiusPlane sizePlane deltaPlane := by
  refine ⟨id, fun z => ‖z‖ ^ 2, ?_⟩
  constructor
  · intro z _; norm_num [deltaPlane]
  · intro z hz; exact hz.trans (by norm_num [radiusPlane, sizePlane])
  · intro z _
    rw [sub_self, abs_zero]
    exact sum_nonneg fun d _ => mul_nonneg (coeff_nonneg d) (pow_nonneg (norm_nonneg _) d)

end FigureEight

-- The list of what the theorems rest on: only the three standard axioms of Lean, and no `sorry`.
#print axioms FigureEight.sixteen_billion_years
#print axioms FigureEight.forty_billion_years
#print axioms FigureEight.plane_without_spin
