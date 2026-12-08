import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace AttentionKL

noncomputable def partition {ι : Type*} (visible : Finset ι) (z : ι → ℝ) : ℝ :=
  ∑ j ∈ visible, Real.exp (z j)

noncomputable def softmax {ι : Type*} (visible : Finset ι) (z : ι → ℝ) (j : ι) : ℝ :=
  Real.exp (z j) / partition visible z

private theorem partition_pos {ι : Type*} {visible : Finset ι} (h : visible.Nonempty)
    (z : ι → ℝ) : 0 < partition visible z :=
  Finset.sum_pos (fun j _ => Real.exp_pos (z j)) h

private theorem softmax_pos {ι : Type*} {visible : Finset ι} (h : visible.Nonempty)
    (z : ι → ℝ) (j : ι) : 0 < softmax visible z j :=
  div_pos (Real.exp_pos (z j)) (partition_pos h z)

private theorem softmax_sum {ι : Type*} {visible : Finset ι} (h : visible.Nonempty)
    (z : ι → ℝ) : (∑ j ∈ visible, softmax visible z j) = 1 := by
  simp only [softmax, ← Finset.sum_div]
  exact div_self (partition_pos h z).ne'

private theorem log_softmax {ι : Type*} {visible : Finset ι} (h : visible.Nonempty)
    (z : ι → ℝ) (j : ι) : Real.log (softmax visible z j) = z j - Real.log (partition visible z) := by
  rw [softmax, Real.log_div (Real.exp_pos (z j)).ne' (partition_pos h z).ne', Real.log_exp]

private theorem exp_tilt_sum {ι : Type*} (visible : Finset ι) (z zhat : ι → ℝ) :
    (∑ j ∈ visible, softmax visible z j * Real.exp (zhat j - z j)) =
      partition visible zhat / partition visible z := by
  unfold partition
  rw [Finset.sum_div]
  apply Finset.sum_congr rfl
  intro j _
  have cancel : z j + (zhat j - z j) = zhat j := by ring
  rw [softmax, div_mul_eq_mul_div, ← Real.exp_add, cancel]
  rfl

/-- The same finite, nonempty support is used in both softmaxes and every sum.
    Instantiate it with the causal prefix to obtain the A2 row identity. -/
theorem forwardKL_eq_log_mgf_sub_mean {ι : Type*} (visible : Finset ι)
    (h : visible.Nonempty) (z zhat : ι → ℝ) :
    (∑ j ∈ visible, softmax visible z j *
      Real.log (softmax visible z j / softmax visible zhat j)) =
      Real.log (∑ j ∈ visible, softmax visible z j * Real.exp (zhat j - z j)) -
        ∑ j ∈ visible, softmax visible z j * (zhat j - z j) := by
  rw [exp_tilt_sum, Real.log_div (partition_pos h zhat).ne' (partition_pos h z).ne']
  calc
    _ = ∑ j ∈ visible, (softmax visible z j *
          (Real.log (partition visible zhat) - Real.log (partition visible z)) -
          softmax visible z j * (zhat j - z j)) := by
      apply Finset.sum_congr rfl
      intro j _
      rw [Real.log_div (softmax_pos h z j).ne' (softmax_pos h zhat j).ne',
        log_softmax h z j, log_softmax h zhat j]
      ring
    _ = _ := by
      rw [Finset.sum_sub_distrib, ← Finset.sum_mul, softmax_sum h, one_mul]

/-- Zero-based causal queries see the prefix through their own position. -/
theorem causal_forwardKL_eq_log_mgf_sub_mean (position : ℕ) (z zhat : ℕ → ℝ) :
    let visible := Finset.range (position + 1)
    (∑ j ∈ visible, softmax visible z j *
      Real.log (softmax visible z j / softmax visible zhat j)) =
      Real.log (∑ j ∈ visible, softmax visible z j * Real.exp (zhat j - z j)) -
        ∑ j ∈ visible, softmax visible z j * (zhat j - z j) :=
  forwardKL_eq_log_mgf_sub_mean _ ⟨0, Finset.mem_range.mpr (Nat.zero_lt_succ position)⟩ z zhat

/-- F4k's L5s signed correction recovers the reference logit. -/
theorem signed_upper_eq_reference (z zhat : ℝ) : zhat + (z - zhat) = z := by
  ring

/-- F4k's L5 absolute envelope has one-sided slack, which is zero for dz ≥ 0. -/
theorem absolute_upper_slack (z zhat : ℝ) :
    zhat + |z - zhat| - z = |z - zhat| - (z - zhat) ∧
      0 ≤ zhat + |z - zhat| - z ∧
      (0 ≤ z - zhat → zhat + |z - zhat| - z = 0) := by
  have identity : zhat + |z - zhat| - z = |z - zhat| - (z - zhat) := by ring
  refine ⟨identity, ?_, ?_⟩
  · rw [identity]
    exact sub_nonneg.mpr (le_abs_self _)
  · intro h
    rw [identity, abs_of_nonneg h, sub_self]

#print axioms forwardKL_eq_log_mgf_sub_mean
#print axioms causal_forwardKL_eq_log_mgf_sub_mean
#print axioms signed_upper_eq_reference
#print axioms absolute_upper_slack

end AttentionKL
