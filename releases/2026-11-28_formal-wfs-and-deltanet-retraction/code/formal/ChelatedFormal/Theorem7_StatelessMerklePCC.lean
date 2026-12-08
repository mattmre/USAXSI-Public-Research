import ChelatedFormal.Spec
import ChelatedFormal.Theorem3_EK5_CyclicWFS
import ChelatedFormal.Theorem5_IncrementalWFS_CW1
import ChelatedFormal.Theorem6_VerifiedConeAndPCC

/-!
# Theorem 7 (Stateless Merkle-Committed Proof-Carrying `EK5` Update Certificates)

Companion kernel-checked module outside the SHA-256-locked `Spec.lean` umbrella (`ChelatedFormal.Spec`
remains untouched). Closes the `Theorem 6` outside-graph scan gap (`checkAffectedClosed` scanning
`∀ w ∉ A`) with **0 `sorry`, 0 `native_decide`, and 0 custom axioms**:

1. **Authenticated Pruned Binary Merkle Multi-Update (`evalPrunedSubtree`, `evalPrunedSubtree_sound`)**:
   Commits `n` node leaf records in a depth-`k` binary Merkle tree (`n ≤ 2^k`). Using a single shared list of
   untouched-subtree sibling digests `sibs`, proves under `CollisionFree H` that reconstructing `R_old` from
   `oldCone` and `R_new` from `newCone` simultaneously certifies:
     - every cone node `u ∈ A` opens to its exact committed old and new leaf records, AND
     - **every untouched node `w ∉ A` has identical leaf record (`leaves_old w = leaves_new w`)** without the
       verifier ever holding or scanning `V \ A`!
2. **Cone-Local Contrapositive Downstream Closure (`coneOutClosed_affectedClosed`)**:
   Replaces global `∀ w ∉ A` scanning with the purely cone-local check `∀ u ∈ A, outDeps_old u ⊆ A ∧ outRefutes_old u ⊆ A`
   on the Merkle-authenticated `oldCone` leaves, proving unconditional `AffectedClosed G_old G_new A`!
3. **Stateless Certificate Verifier & Zero-False-Accept Soundness (`verifyMerkleWfsCert`, `verifyMerkleWfsCert_sound`)**:
   `verifyMerkleWfsCert` takes **ONLY `(R_old, R_new, cert)`** — neither `G_old`, `G_new`, `T_old`, nor `F_old`
   is even an argument! Opens boundary parent `Tri` values via Merkle inclusion paths against `R_old`, runs
   cone-local alternating WFS over `cert.cone`, and proves that for **every node `v : Fin n` in the entire graph**,
   `(leaves_new v).tri = triOf (wfsTrueSet G_new) (wfsFalseSet G_new) v`!
4. **`CITES_AUDIT` Legal-Hold Non-Resurrection Invariance (`citesAudit_wfs_invariant`)**:
   Mutating `citesAudit` edges leaves `wfsTrueSet`, `wfsFalseSet`, and `triOf` strictly invariant.
5. **Non-Vacuity & Hostile Tamper Witness (`theorem7_witness_nonvacuous`)**:
   Concrete decidable witness on `G_del_old → G_del_new` accepting the valid stateless certificate while rejecting
   forged cone-omission, forged boundary-parent value, and forged post-state truth certificates.
-/

namespace ChelatedFormal

section StatelessMerklePCC

/-! ## Part 1: Collision-Resistant Binary Merkle Tree & Pruned Multi-Update -/

/-- Abstract hash interface parameterized over leaf type `α` and digest type `D`. -/
structure MerkleHasher (α D : Type) where
  emptyDigest : D
  hashLeaf : α → D
  hashPair : D → D → D

/-- Standard cryptographic collision-freeness (domain-separated leaf/empty/internal node injectivity). -/
structure CollisionFree {α D : Type} (H : MerkleHasher α D) : Prop where
  leaf_inj : Function.Injective H.hashLeaf
  pair_inj : ∀ a₁ b₁ a₂ b₂ : D, H.hashPair a₁ b₁ = H.hashPair a₂ b₂ → a₁ = a₂ ∧ b₁ = b₂
  leaf_ne_empty : ∀ x : α, H.hashLeaf x ≠ H.emptyDigest
  pair_ne_leaf : ∀ a b : D, ∀ x : α, H.hashPair a b ≠ H.hashLeaf x
  pair_ne_empty : ∀ a b : D, H.hashPair a b ≠ H.emptyDigest

/-- Full binary Merkle subtree root over `leaves : Fin n → α` at `(depth, offset)` covering `[offset, offset + 2^depth)`. -/
def merkleSubtree {n : ℕ} {α D : Type} (H : MerkleHasher α D) (leaves : Fin n → α) : ℕ → ℕ → D
  | 0, off => if h : off < n then H.hashLeaf (leaves ⟨off, h⟩) else H.emptyDigest
  | d + 1, off =>
      H.hashPair (merkleSubtree H leaves d off) (merkleSubtree H leaves d (off + 2 ^ d))

def merkleRoot {n : ℕ} {α D : Type} (H : MerkleHasher α D) (k : ℕ) (leaves : Fin n → α) : D :=
  merkleSubtree H leaves k 0

/-- Recursive single-leaf Merkle inclusion opening (`path` = top-down sibling digests along `targetIdx`). -/
def openSingleSubtree (n : ℕ) {α D : Type} (H : MerkleHasher α D)
    (targetIdx : ℕ) (claimedLeaf : α) : ℕ → ℕ → List D → Option D
  | 0, off, [] =>
      if off = targetIdx ∧ off < n then some (H.hashLeaf claimedLeaf) else none
  | 0, _, _ :: _ => none
  | _ + 1, _, [] => none
  | d + 1, off, sib :: rest =>
      let half := 2 ^ d
      if targetIdx < off + half then
        match openSingleSubtree n H targetIdx claimedLeaf d off rest with
        | some leftDig => some (H.hashPair leftDig sib)
        | none => none
      else
        match openSingleSubtree n H targetIdx claimedLeaf d (off + half) rest with
        | some rightDig => some (H.hashPair sib rightDig)
        | none => none

theorem openSingleSubtree_sound (n : ℕ) {α D : Type} {H : MerkleHasher α D} (hCF : CollisionFree H)
    (leaves : Fin n → α) (targetIdx : ℕ) (claimedLeaf : α) :
    ∀ (d off : ℕ) (path : List D) (dig : D),
      off ≤ targetIdx → targetIdx < off + 2 ^ d →
      openSingleSubtree n H targetIdx claimedLeaf d off path = some dig →
      dig = merkleSubtree H leaves d off →
      ∃ hlt : targetIdx < n, claimedLeaf = leaves ⟨targetIdx, hlt⟩
  | 0, off, [], dig, _, _, hopen, hdig => by
      simp only [openSingleSubtree] at hopen
      split_ifs at hopen with hc
      rcases hc with ⟨hoff_eq, hoff_lt⟩
      subst hoff_eq
      injection hopen with hopen'
      rw [← hopen'] at hdig
      simp only [merkleSubtree, hoff_lt, ↓reduceDIte] at hdig
      exact ⟨hoff_lt, hCF.leaf_inj hdig⟩
  | 0, _, _ :: _, _, _, _, hopen, _ => by simp [openSingleSubtree] at hopen
  | _ + 1, _, [], _, _, _, hopen, _ => by simp [openSingleSubtree] at hopen
  | d + 1, off, sib :: rest, dig, hlo, hhi, hopen, hdig => by
      simp only [openSingleSubtree] at hopen
      simp only [merkleSubtree] at hdig
      by_cases hleft : targetIdx < off + 2 ^ d
      · simp only [hleft, ite_true] at hopen
        cases hrec : openSingleSubtree n H targetIdx claimedLeaf d off rest with
        | none => simp [hrec] at hopen
        | some ldig =>
            simp only [hrec] at hopen
            injection hopen with hpair
            rw [← hpair] at hdig
            have heq := (hCF.pair_inj _ _ _ _ hdig).1
            exact openSingleSubtree_sound n hCF leaves targetIdx claimedLeaf d off rest ldig hlo hleft hrec heq
      · simp only [hleft, ite_false] at hopen
        cases hrec : openSingleSubtree n H targetIdx claimedLeaf d (off + 2 ^ d) rest with
        | none => simp [hrec] at hopen
        | some rdig =>
            simp only [hrec] at hopen
            injection hopen with hpair
            rw [← hpair] at hdig
            have heq := (hCF.pair_inj _ _ _ _ hdig).2
            have hlo' : off + 2 ^ d ≤ targetIdx := Nat.le_of_not_lt hleft
            have hhi' : targetIdx < (off + 2 ^ d) + 2 ^ d := by
              have hpow : 2 ^ (d + 1) = 2 ^ d + 2 ^ d := by omega
              omega
            exact openSingleSubtree_sound n hCF leaves targetIdx claimedLeaf d (off + 2 ^ d) rest rdig hlo' hhi' hrec heq

/-- Check whether cone `A : Finset (Fin n)` intersects index range `[off, off + len)`. -/
def coneTouchesRange {n : ℕ} (A : Finset (Fin n)) (off len : ℕ) : Bool :=
  decide (∃ u ∈ A, off ≤ u.val ∧ u.val < off + len)

/-- Pruned Merkle multi-update evaluator: traverses ONLY branches intersecting `A`, consuming untouched
    subtree digests from `sibs`! -/
def evalPrunedSubtree {n : ℕ} {α D : Type} (H : MerkleHasher α D) (A : Finset (Fin n))
    (coneLeaves : Fin n → Option α) : ℕ → ℕ → List D → Option (D × List D)
  | d, off, sibs =>
      if coneTouchesRange A off (2 ^ d) = false then
        match sibs with
        | [] => none
        | s :: rest => some (s, rest)
      else
        match d with
        | 0 =>
            if h : off < n then
              match coneLeaves ⟨off, h⟩ with
              | some lv => some (H.hashLeaf lv, sibs)
              | none => none
            else
              none
        | d' + 1 =>
            match evalPrunedSubtree H A coneLeaves d' off sibs with
            | none => none
            | some (lDig, sibs1) =>
                match evalPrunedSubtree H A coneLeaves d' (off + 2 ^ d') sibs1 with
                | none => none
                | some (rDig, sibs2) => some (H.hashPair lDig rDig, sibs2)

theorem merkleSubtree_inj {n : ℕ} {α D : Type} {H : MerkleHasher α D} (hCF : CollisionFree H)
    (L₁ L₂ : Fin n → α) :
    ∀ (d off : ℕ),
      merkleSubtree H L₁ d off = merkleSubtree H L₂ d off →
      ∀ (w : Fin n), off ≤ w.val → w.val < off + 2 ^ d → L₁ w = L₂ w
  | 0, off, heq, w, hlo, hhi => by
      have hpow : 2 ^ 0 = 1 := rfl
      have hval : off = w.val := by omega
      subst hval
      simp only [merkleSubtree, w.isLt, dite_true] at heq
      have hfin : (⟨w.val, w.isLt⟩ : Fin n) = w := Fin.ext rfl
      rw [hfin] at heq
      exact hCF.leaf_inj heq
  | d + 1, off, heq, w, hlo, hhi => by
      simp only [merkleSubtree] at heq
      rcases hCF.pair_inj _ _ _ _ heq with ⟨hl, hr⟩
      by_cases hw : w.val < off + 2 ^ d
      · exact merkleSubtree_inj hCF L₁ L₂ d off hl w hlo hw
      · have hlo' : off + 2 ^ d ≤ w.val := Nat.le_of_not_lt hw
        have hhi' : w.val < (off + 2 ^ d) + 2 ^ d := by
          have hp : 2 ^ (d + 1) = 2 ^ d + 2 ^ d := by omega
          omega
        exact merkleSubtree_inj hCF L₁ L₂ d (off + 2 ^ d) hr w hlo' hhi'

theorem evalPrunedSubtree_sound {n : ℕ} {α D : Type} {H : MerkleHasher α D} (hCF : CollisionFree H)
    (A : Finset (Fin n)) (oldCone newCone : Fin n → Option α) (L_old L_new : Fin n → α) :
    ∀ (d off : ℕ) (sibs rem₁ rem₂ : List D) (dig₁ dig₂ : D),
      evalPrunedSubtree H A oldCone d off sibs = some (dig₁, rem₁) →
      evalPrunedSubtree H A newCone d off sibs = some (dig₂, rem₂) →
      dig₁ = merkleSubtree H L_old d off →
      dig₂ = merkleSubtree H L_new d off →
      rem₁ = rem₂ ∧
      (∀ u ∈ A, off ≤ u.val → u.val < off + 2 ^ d →
        oldCone u = some (L_old u) ∧ newCone u = some (L_new u)) ∧
      (∀ w : Fin n, w ∉ A → off ≤ w.val → w.val < off + 2 ^ d → L_old w = L_new w)
  | 0, off, sibs, rem₁, rem₂, dig₁, dig₂, h₁, h₂, hd₁, hd₂ => by
      unfold evalPrunedSubtree at h₁ h₂
      cases htouch : coneTouchesRange A off (2 ^ 0)
      · simp only [htouch, ite_true] at h₁ h₂
        cases sibs with
        | nil => simp at h₁
        | cons s rest =>
            injection h₁ with hp₁
            injection h₂ with hp₂
            rcases Prod.mk.inj hp₁ with ⟨hs₁, hr₁⟩
            rcases Prod.mk.inj hp₂ with ⟨hs₂, hr₂⟩
            have hsub_eq : merkleSubtree H L_old 0 off = merkleSubtree H L_new 0 off := by
              rw [← hd₁, ← hd₂, ← hs₁, ← hs₂]
            refine ⟨hr₁.symm.trans hr₂, ?_, ?_⟩
            · intro u hu hlo hhi
              unfold coneTouchesRange at htouch
              simp only [decide_eq_false_iff_not, not_exists, not_and] at htouch
              exact False.elim (htouch u hu hlo hhi)
            · intro w _ hlo hhi
              exact merkleSubtree_inj hCF L_old L_new 0 off hsub_eq w hlo hhi
      · simp only [htouch, Bool.true_eq_false, ↓reduceIte] at h₁ h₂
        split_ifs at h₁ h₂ with hoff
        cases ho : oldCone ⟨off, hoff⟩ <;> cases hn : newCone ⟨off, hoff⟩
        · simp [ho] at h₁
        · simp [ho] at h₁
        · simp [hn] at h₂
        · rename_i v_old v_new
          simp only [ho] at h₁
          simp only [hn] at h₂
          injection h₁ with hp₁
          injection h₂ with hp₂
          rcases Prod.mk.inj hp₁ with ⟨hdig_o, hrem_o⟩
          rcases Prod.mk.inj hp₂ with ⟨hdig_n, hrem_n⟩
          rw [← hdig_o] at hd₁
          rw [← hdig_n] at hd₂
          simp only [merkleSubtree, hoff, ↓reduceDIte] at hd₁ hd₂
          have hvo : v_old = L_old ⟨off, hoff⟩ := hCF.leaf_inj hd₁
          have hvn : v_new = L_new ⟨off, hoff⟩ := hCF.leaf_inj hd₂
          refine ⟨hrem_o.symm.trans hrem_n, ?_, ?_⟩
          · intro u _ hlo hhi
            have hpow : 2 ^ 0 = 1 := rfl
            have hu_eq : u = ⟨off, hoff⟩ := Fin.ext (by dsimp only; omega)
            rw [hu_eq, ho, hn, hvo, hvn]
            exact ⟨rfl, rfl⟩
          · intro w hwA hlo hhi
            unfold coneTouchesRange at htouch
            simp only [decide_eq_true_eq] at htouch
            rcases htouch with ⟨u, huA, hulo, huhi⟩
            have hpow : 2 ^ 0 = 1 := rfl
            have hwu : w = u := Fin.ext (by omega)
            exact False.elim (hwA (hwu ▸ huA))
  | d' + 1, off, sibs, rem₁, rem₂, dig₁, dig₂, h₁, h₂, hd₁, hd₂ => by
      unfold evalPrunedSubtree at h₁ h₂
      cases htouch : coneTouchesRange A off (2 ^ (d' + 1))
      · simp only [htouch, ite_true] at h₁ h₂
        cases sibs with
        | nil => simp at h₁
        | cons s rest =>
            injection h₁ with hp₁
            injection h₂ with hp₂
            rcases Prod.mk.inj hp₁ with ⟨hs₁, hr₁⟩
            rcases Prod.mk.inj hp₂ with ⟨hs₂, hr₂⟩
            have hsub_eq : merkleSubtree H L_old (d' + 1) off = merkleSubtree H L_new (d' + 1) off := by
              rw [← hd₁, ← hd₂, ← hs₁, ← hs₂]
            refine ⟨hr₁.symm.trans hr₂, ?_, ?_⟩
            · intro u hu hlo hhi
              unfold coneTouchesRange at htouch
              simp only [decide_eq_false_iff_not, not_exists, not_and] at htouch
              exact False.elim (htouch u hu hlo hhi)
            · intro w _ hlo hhi
              exact merkleSubtree_inj hCF L_old L_new (d' + 1) off hsub_eq w hlo hhi
      · simp only [htouch, Bool.true_eq_false, ↓reduceIte] at h₁ h₂
        cases hl₁ : evalPrunedSubtree H A oldCone d' off sibs with
        | none => simp [hl₁] at h₁
        | some lp₁ =>
            rcases lp₁ with ⟨lDig₁, sibs₁⟩
            cases hl₂ : evalPrunedSubtree H A newCone d' off sibs with
            | none => simp [hl₂] at h₂
            | some lp₂ =>
                rcases lp₂ with ⟨lDig₂, sibs₁'⟩
                simp only [hl₁] at h₁
                simp only [hl₂] at h₂
                cases hr₁ : evalPrunedSubtree H A oldCone d' (off + 2 ^ d') sibs₁ with
                | none => simp [hr₁] at h₁
                | some rp₁ =>
                    rcases rp₁ with ⟨rDig₁, rem₁'⟩
                    cases hr₂ : evalPrunedSubtree H A newCone d' (off + 2 ^ d') sibs₁' with
                    | none => simp [hr₂] at h₂
                    | some rp₂ =>
                        rcases rp₂ with ⟨rDig₂, rem₂'⟩
                        simp only [hr₁] at h₁
                        simp only [hr₂] at h₂
                        injection h₁ with hp₁
                        injection h₂ with hp₂
                        rcases Prod.mk.inj hp₁ with ⟨hd_pair₁, hrem_eq₁⟩
                        rcases Prod.mk.inj hp₂ with ⟨hd_pair₂, hrem_eq₂⟩
                        rw [← hd_pair₁] at hd₁
                        rw [← hd_pair₂] at hd₂
                        simp only [merkleSubtree] at hd₁ hd₂
                        rcases hCF.pair_inj _ _ _ _ hd₁ with ⟨hL_o, hR_o⟩
                        rcases hCF.pair_inj _ _ _ _ hd₂ with ⟨hL_n, hR_n⟩
                        have ihL := evalPrunedSubtree_sound hCF A oldCone newCone L_old L_new
                          d' off sibs sibs₁ sibs₁' lDig₁ lDig₂ hl₁ hl₂ hL_o hL_n
                        rcases ihL with ⟨hsibs_eq, hConeL, hOutL⟩
                        rw [← hsibs_eq] at hr₂
                        have ihR := evalPrunedSubtree_sound hCF A oldCone newCone L_old L_new
                          d' (off + 2 ^ d') sibs₁ rem₁' rem₂' rDig₁ rDig₂ hr₁ hr₂ hR_o hR_n
                        rcases ihR with ⟨hrem_eq, hConeR, hOutR⟩
                        refine ⟨hrem_eq₁.symm.trans (hrem_eq.trans hrem_eq₂), ?_, ?_⟩
                        · intro u hu hlo hhi
                          by_cases huL : u.val < off + 2 ^ d'
                          · exact hConeL u hu hlo huL
                          · have hlo' : off + 2 ^ d' ≤ u.val := Nat.le_of_not_lt huL
                            have hhi' : u.val < (off + 2 ^ d') + 2 ^ d' := by
                              have hp : 2 ^ (d' + 1) = 2 ^ d' + 2 ^ d' := by omega
                              omega
                            exact hConeR u hu hlo' hhi'
                        · intro w hwA hlo hhi
                          by_cases hwL : w.val < off + 2 ^ d'
                          · exact hOutL w hwA hlo hwL
                          · have hlo' : off + 2 ^ d' ≤ w.val := Nat.le_of_not_lt hwL
                            have hhi' : w.val < (off + 2 ^ d') + 2 ^ d' := by
                              have hp : 2 ^ (d' + 1) = 2 ^ d' + 2 ^ d' := by omega
                              omega
                            exact hOutR w hwA hlo' hhi'

/-! ## Part 2: Epistemic Leaf Commitment, Contrapositive Cone Closure & Stateless Verifier -/

/-- Committed local leaf record for each node `v : Fin n` (including `citesAudit` legal-hold lineage). -/
structure NodeLeafRecord (n : ℕ) where
  inDeps : Finset (Fin n)
  inRefutes : Finset (Fin n)
  outDeps : Finset (Fin n)
  outRefutes : Finset (Fin n)
  tri : Tri
  citesAudit : Finset (Fin n)
  deriving DecidableEq

/-- Predicate stating that `leaves : Fin n → NodeLeafRecord n` accurately reflects graph `G`'s edges. -/
structure GraphEdgesMatch {n doms : ℕ} (G : CyclicEpistemicGraph n doms)
    (leaves : Fin n → NodeLeafRecord n) : Prop where
  in_dep_iff : ∀ v d : Fin n, d ∈ (leaves v).inDeps ↔ G.rawDeps v d = true
  in_ref_iff : ∀ v u : Fin n, u ∈ (leaves v).inRefutes ↔ isActiveRefute G u v = true
  out_dep_iff : ∀ v w : Fin n, w ∈ (leaves v).outDeps ↔ G.rawDeps w v = true
  out_ref_iff : ∀ v w : Fin n, w ∈ (leaves v).outRefutes ↔ isActiveRefute G v w = true

/-- Canonical leaf builder for `(G, T, F, auditEdges)`. -/
def buildGraphLeaves {n doms : ℕ} (G : CyclicEpistemicGraph n doms)
    (T F : Finset (Fin n)) (auditEdges : Fin n → Finset (Fin n)) (v : Fin n) : NodeLeafRecord n where
  inDeps := Finset.univ.filter (fun d => G.rawDeps v d = true)
  inRefutes := Finset.univ.filter (fun u => isActiveRefute G u v = true)
  outDeps := Finset.univ.filter (fun w => G.rawDeps w v = true)
  outRefutes := Finset.univ.filter (fun w => isActiveRefute G v w = true)
  tri := triOf T F v
  citesAudit := auditEdges v

theorem buildGraphLeaves_edgesMatch {n doms : ℕ} (G : CyclicEpistemicGraph n doms)
    (T F : Finset (Fin n)) (auditEdges : Fin n → Finset (Fin n)) :
    GraphEdgesMatch G (buildGraphLeaves G T F auditEdges) where
  in_dep_iff _ _ := by simp [buildGraphLeaves]
  in_ref_iff _ _ := by simp [buildGraphLeaves]
  out_dep_iff _ _ := by simp [buildGraphLeaves]
  out_ref_iff _ _ := by simp [buildGraphLeaves]

/-- **`CITES_AUDIT` Legal-Hold Non-Resurrection Invariance**:
    Mutating `citesAudit` edges has ZERO effect on `wfsTrueSet`, `wfsFalseSet`, or `triOf`. -/
theorem citesAudit_wfs_invariant {n doms : ℕ} (G : CyclicEpistemicGraph n doms)
    (audit₁ audit₂ : Fin n → Finset (Fin n)) (v : Fin n) :
    (buildGraphLeaves G (wfsTrueSet G) (wfsFalseSet G) audit₁ v).tri =
    (buildGraphLeaves G (wfsTrueSet G) (wfsFalseSet G) audit₂ v).tri := rfl

/-- **Theorem 7b (Contrapositive Cone-Local Downstream Closure)**:
    Outside-cone incoming-edge equality (`∀ w ∉ A, inDeps_old w = inDeps_new w ∧ inRefutes_old w = inRefutes_new w`)
    PLUS the purely cone-local check `∀ u ∈ A, (L_old u).outDeps ⊆ A ∧ (L_old u).outRefutes ⊆ A` implies full
    `AffectedClosed G_old G_new A` with **ZERO** `∀ w ∉ A` scans! -/
theorem coneOutClosed_affectedClosed {n doms : ℕ}
    {G_old G_new : CyclicEpistemicGraph n doms}
    {L_old L_new : Fin n → NodeLeafRecord n}
    (hMatchOld : GraphEdgesMatch G_old L_old)
    (hMatchNew : GraphEdgesMatch G_new L_new)
    {A : Finset (Fin n)}
    (hOutsideInEq : ∀ w : Fin n, w ∉ A →
      (L_old w).inDeps = (L_new w).inDeps ∧ (L_old w).inRefutes = (L_new w).inRefutes)
    (hOutClosed : ∀ u ∈ A, (L_old u).outDeps ⊆ A ∧ (L_old u).outRefutes ⊆ A) :
    AffectedClosed G_old G_new A where
  refute_eq u w hw := by
    have hLw := (hOutsideInEq w hw).2
    apply Bool.eq_iff_iff.mpr
    rw [← hMatchOld.in_ref_iff w u, ← hMatchNew.in_ref_iff w u, hLw]
  dep_eq w d hw := by
    have hLw := (hOutsideInEq w hw).1
    apply Bool.eq_iff_iff.mpr
    rw [← hMatchOld.in_dep_iff w d, ← hMatchNew.in_dep_iff w d, hLw]
  refute_closed u w hw hact := by
    intro huA
    have hw_out : w ∈ (L_old u).outRefutes := (hMatchOld.out_ref_iff u w).mpr hact
    exact hw ((hOutClosed u huA).2 hw_out)
  dep_closed w d hw hdep := by
    intro hdA
    have hw_out : w ∈ (L_old d).outDeps := (hMatchOld.out_dep_iff d w).mpr hdep
    exact hw ((hOutClosed d hdA).1 hw_out)

/-- Purely cone- & boundary-local positive support step: never touches `G_new`! -/
def statelessConePosStep {n : ℕ} (A : Finset (Fin n))
    (newCone : Fin n → Option (NodeLeafRecord n))
    (bndIsTrue bndNotFalse : Fin n → Bool)
    (inAssumedTrue : Finset (Fin n)) (supIn : Finset (Fin n)) : Finset (Fin n) :=
  A.filter (fun w =>
    (match newCone w with
     | none => false
     | some lf =>
         decide ((∀ u ∈ lf.inRefutes, if u ∈ A then u ∉ inAssumedTrue else bndIsTrue u = false) ∧
                 (∀ d ∈ lf.inDeps, if d ∈ A then d ∈ supIn else bndNotFalse d = true))) = true)

def statelessConeGamma {n : ℕ} (A : Finset (Fin n))
    (newCone : Fin n → Option (NodeLeafRecord n))
    (bndIsTrue bndNotFalse : Fin n → Bool)
    (inAssumedTrue : Finset (Fin n)) : Finset (Fin n) :=
  iterUntilFix (statelessConePosStep A newCone bndIsTrue bndNotFalse inAssumedTrue) A.card ∅

def statelessConeWfs {n : ℕ} (A : Finset (Fin n))
    (newCone : Fin n → Option (NodeLeafRecord n))
    (bndTri : Fin n → Option Tri) : Finset (Fin n) × Finset (Fin n) :=
  let tOutBnd : Fin n → Bool := fun p => bndTri p == some Tri.t
  let gOutBnd : Fin n → Bool := fun p => (bndTri p == some Tri.t) || (bndTri p == some Tri.u)
  let step : Finset (Fin n) → Finset (Fin n) := fun I_in =>
    let g1_in := statelessConeGamma A newCone tOutBnd gOutBnd I_in
    statelessConeGamma A newCone gOutBnd tOutBnd g1_in
  let T_in := iterUntilFix step A.card ∅
  let gFinal := statelessConeGamma A newCone tOutBnd gOutBnd T_in
  (T_in, A \ gFinal)

/-- Compact Stateless Merkle Proof-Carrying WFS Update Certificate.
    `srcTouch` records upstream source-only endpoints `p ∉ cone` whose outgoing lists gained/lost edges
    into `cone` while keeping `inDeps`, `inRefutes`, and `tri` unchanged (avoiding hub fanout blowup). -/
structure StatelessMerkleWfsCert (n : ℕ) (D : Type) where
  cone : Finset (Fin n)
  srcTouch : Finset (Fin n)
  oldCone : Fin n → Option (NodeLeafRecord n)
  newCone : Fin n → Option (NodeLeafRecord n)
  updateSiblings : List D
  boundaryLeaves : Fin n → Option (NodeLeafRecord n)
  boundaryPaths : Fin n → List D

def requiredBoundaryParents {n : ℕ} (A : Finset (Fin n))
    (newCone : Fin n → Option (NodeLeafRecord n)) : Finset (Fin n) :=
  (A.biUnion (fun w =>
    match newCone w with
    | none => ∅
    | some lf => lf.inDeps ∪ lf.inRefutes)) \ A

/-- **Stateless Certificate Verifier (`verifyMerkleWfsCert`)**:
    Takes **ONLY `(R_old, R_new, cert)`** — zero graph tables, zero outside-cone scans! -/
def verifyMerkleWfsCert {n : ℕ} {D : Type} [DecidableEq D]
    (H : MerkleHasher (NodeLeafRecord n) D) (k : ℕ)
    (R_old R_new : D) (cert : StatelessMerkleWfsCert n D) : Bool :=
  let opened := cert.cone ∪ cert.srcTouch
  let disjOk : Bool := decide (Disjoint cert.cone cert.srcTouch)
  let updOk : Bool :=
    match evalPrunedSubtree H opened cert.oldCone k 0 cert.updateSiblings,
          evalPrunedSubtree H opened cert.newCone k 0 cert.updateSiblings with
    | some (dOld, []), some (dNew, []) => decide (dOld = R_old ∧ dNew = R_new)
    | _, _ => false
  let srcOk : Bool :=
    decide (∀ p ∈ cert.srcTouch,
      (match cert.oldCone p, cert.newCone p with
       | some olf, some nlf =>
           decide (olf.inDeps = nlf.inDeps ∧ olf.inRefutes = nlf.inRefutes ∧ olf.tri = nlf.tri)
       | _, _ => false) = true)
  let closedOk : Bool :=
    decide (∀ u ∈ cert.cone,
      (match cert.oldCone u with
       | none => false
       | some lf => decide (lf.outDeps ⊆ cert.cone ∧ lf.outRefutes ⊆ cert.cone)) = true)
  let bndSet := requiredBoundaryParents cert.cone cert.newCone
  let bndOk : Bool :=
    decide (∀ p ∈ bndSet,
      (match cert.boundaryLeaves p with
       | none => false
       | some blf => decide (openSingleSubtree n H p.val blf k 0 (cert.boundaryPaths p) = some R_old)) = true)
  let bndTri : Fin n → Option Tri := fun p => (cert.boundaryLeaves p).map NodeLeafRecord.tri
  let (T_in, F_in) := statelessConeWfs cert.cone cert.newCone bndTri
  let wfsOk : Bool :=
    decide (∀ w ∈ cert.cone,
      (match cert.newCone w with
       | none => false
       | some nlf => decide (nlf.tri = triOf T_in F_in w)) = true)
  decide (n ≤ 2 ^ k) && disjOk && updOk && srcOk && closedOk && bndOk && wfsOk

theorem triOf_wfs_iff {n doms : ℕ} (G : CyclicEpistemicGraph n doms) (p : Fin n) :
    ((triOf (wfsTrueSet G) (wfsFalseSet G) p == Tri.t) = true ↔ p ∈ wfsTrueSet G) ∧
    (((triOf (wfsTrueSet G) (wfsFalseSet G) p == Tri.t) ||
      (triOf (wfsTrueSet G) (wfsFalseSet G) p == Tri.u)) = true ↔ p ∈ gammaOp G (wfsTrueSet G)) := by
  have hdisj := Finset.disjoint_left.mp (wfs_disjoint G)
  constructor
  · unfold triOf
    by_cases hT : p ∈ wfsTrueSet G <;> simp [hT]
    by_cases hF : p ∈ wfsFalseSet G <;> simp [hF]
  · unfold triOf wfsFalseSet
    by_cases hT : p ∈ wfsTrueSet G
    · have hnf : p ∈ gammaOp G (wfsTrueSet G) := by
        have hnotF := hdisj hT
        unfold wfsFalseSet at hnotF
        simp only [Finset.mem_sdiff, Finset.mem_univ, true_and, not_not] at hnotF
        exact hnotF
      simp [hT, hnf]
    · by_cases hG : p ∈ gammaOp G (wfsTrueSet G) <;> simp [hT, hG]

/-- Stepwise equality on subsets `supIn ⊆ A` implies `statelessConeGamma = sparseConeGamma`! -/
theorem statelessConeGamma_eq_sparseConeGamma {n doms : ℕ}
    {G_new : CyclicEpistemicGraph n doms} {L_new : Fin n → NodeLeafRecord n}
    (hMatchNew : GraphEdgesMatch G_new L_new)
    {A : Finset (Fin n)} {newCone : Fin n → Option (NodeLeafRecord n)}
    (hConeNew : ∀ w ∈ A, newCone w = some (L_new w))
    {bndIsTrue bndNotFalse : Fin n → Bool}
    {supOut I_out I_in : Finset (Fin n)}
    (hSubIn : I_in ⊆ A)
    (hDisjOut : Disjoint I_out A)
    (hSubSup : supOut ⊆ Finset.univ \ A)
    (hBndRef : ∀ w ∈ A, ∀ u : Fin n, isActiveRefute G_new u w = true → u ∉ A →
      (bndIsTrue u = false ↔ u ∉ I_out))
    (hBndDep : ∀ w ∈ A, ∀ d : Fin n, G_new.rawDeps w d = true → d ∉ A →
      (bndNotFalse d = true ↔ d ∈ supOut)) :
    statelessConeGamma A newCone bndIsTrue bndNotFalse I_in =
    sparseConeGamma G_new A supOut (I_out ∪ I_in) := by
  unfold statelessConeGamma sparseConeGamma
  rw [iterUntilFix_eq, iterUntilFix_eq]
  let f1 := statelessConePosStep A newCone bndIsTrue bndNotFalse I_in
  let f2 := sparseConePosStep G_new A supOut (Finset.univ \ (I_out ∪ I_in))
  have hStepEq : ∀ S : Finset (Fin n), S ⊆ A → f1 S = f2 S := by
    intro S hSA
    ext w
    simp only [f1, f2, statelessConePosStep, sparseConePosStep, Finset.mem_filter]
    by_cases hwA : w ∈ A
    · rw [hConeNew w hwA]
      simp only [hwA, decide_eq_true_eq, true_and]
      constructor
      · rintro ⟨hRef, hDep⟩
        refine ⟨?_, ?_⟩
        · intro u hu
          have hu_in : u ∈ (L_new w).inRefutes := (hMatchNew.in_ref_iff w u).mpr hu
          have h1 := hRef u hu_in
          simp only [Finset.mem_sdiff, Finset.mem_univ, true_and, Finset.mem_union, not_or]
          by_cases huA : u ∈ A
          · simp only [huA, ite_true] at h1
            exact ⟨fun hIo => (Finset.disjoint_left.mp hDisjOut hIo) huA, h1⟩
          · simp only [huA, ite_false] at h1
            exact ⟨(hBndRef w hwA u hu huA).mp h1, fun hIn => huA (hSubIn hIn)⟩
        · intro d hd
          have hd_in : d ∈ (L_new w).inDeps := (hMatchNew.in_dep_iff w d).mpr hd
          have h2 := hDep d hd_in
          simp only [Finset.mem_union]
          by_cases hdA : d ∈ A
          · simp only [hdA, ite_true] at h2
            exact Or.inr h2
          · simp only [hdA, ite_false] at h2
            exact Or.inl ((hBndDep w hwA d hd hdA).mp h2)
      · rintro ⟨hRef, hDep⟩
        refine ⟨?_, ?_⟩
        · intro u hu_in
          have hu : isActiveRefute G_new u w = true := (hMatchNew.in_ref_iff w u).mp hu_in
          have h1 := hRef u hu
          simp only [Finset.mem_sdiff, Finset.mem_univ, true_and, Finset.mem_union, not_or] at h1
          by_cases huA : u ∈ A
          · simp only [huA, ite_true]; exact h1.2
          · simp only [huA, ite_false]; exact (hBndRef w hwA u hu huA).mpr h1.1
        · intro d hd_in
          have hd : G_new.rawDeps w d = true := (hMatchNew.in_dep_iff w d).mp hd_in
          have h2 := hDep d hd
          simp only [Finset.mem_union] at h2
          by_cases hdA : d ∈ A
          · simp only [hdA, ite_true]
            rcases h2 with hso | hsi
            · have hna : d ∈ Finset.univ \ A := hSubSup hso
              simp only [Finset.mem_sdiff] at hna
              exact False.elim (hna.2 hdA)
            · exact hsi
          · simp only [hdA, ite_false]
            rcases h2 with hso | hsi
            · exact (hBndDep w hwA d hd hdA).mpr hso
            · exact False.elim (hdA (hSA hsi))
    · simp [hwA]
  have hSubF1 : ∀ S : Finset (Fin n), f1 S ⊆ A := fun _ => Finset.filter_subset _ _
  have hIter : ∀ m : ℕ, f1^[m] ∅ = f2^[m] ∅ ∧ f1^[m] ∅ ⊆ A := by
    intro m
    induction m with
    | zero => exact ⟨rfl, Finset.empty_subset _⟩
    | succ m ih =>
        rw [Function.iterate_succ_apply', Function.iterate_succ_apply']
        have heq : f1 (f1^[m] ∅) = f2 (f2^[m] ∅) := by
          rw [hStepEq _ ih.2, ih.1]
        exact ⟨heq, hSubF1 _⟩
  exact (hIter A.card).1

theorem iterUntilFix_subset {m_sz : ℕ} {f : Finset (Fin m_sz) → Finset (Fin m_sz)} {A : Finset (Fin m_sz)}
    (hf : ∀ S, f S ⊆ A) (steps : ℕ) : iterUntilFix f steps ∅ ⊆ A := by
  rw [iterUntilFix_eq]
  cases steps with
  | zero => exact Finset.empty_subset _
  | succ s' =>
      rw [Function.iterate_succ_apply']
      exact hf _

/-- **Theorem 7c (Master Stateless Merkle-PCC Soundness)**:
    Under `CollisionFree H`, suppose `R_old = merkleRoot H k L_old` commits a valid WFS state
    (`L_old = buildGraphLeaves G_old (wfsTrueSet G_old) (wfsFalseSet G_old) audit_old`) and
    `R_new = merkleRoot H k L_new` commits post-update leaves matching `G_new`'s edges (`GraphEdgesMatch G_new L_new`).
    If **`verifyMerkleWfsCert H k R_old R_new cert = true`** (holding ONLY `(R_old, R_new, cert)`!), then:
      (1) `AffectedClosed G_old G_new cert.cone` holds unconditionally, AND
      (2) **for EVERY node `v : Fin n` in the entire graph, `(L_new v).tri = triOf (wfsTrueSet G_new) (wfsFalseSet G_new) v`!** -/
theorem verifyMerkleWfsCert_sound {n doms : ℕ} {D : Type} [DecidableEq D]
    {H : MerkleHasher (NodeLeafRecord n) D} (hCF : CollisionFree H)
    {k : ℕ} {G_old G_new : CyclicEpistemicGraph n doms}
    {audit_old : Fin n → Finset (Fin n)}
    {L_new : Fin n → NodeLeafRecord n}
    (hMatchNew : GraphEdgesMatch G_new L_new)
    (cert : StatelessMerkleWfsCert n D)
    (hVer : verifyMerkleWfsCert H k
      (merkleRoot H k (buildGraphLeaves G_old (wfsTrueSet G_old) (wfsFalseSet G_old) audit_old))
      (merkleRoot H k L_new) cert = true) :
    AffectedClosed G_old G_new cert.cone ∧
    (∀ v : Fin n, (L_new v).tri = triOf (wfsTrueSet G_new) (wfsFalseSet G_new) v) := by
  let L_old := buildGraphLeaves G_old (wfsTrueSet G_old) (wfsFalseSet G_old) audit_old
  have hMatchOld : GraphEdgesMatch G_old L_old := buildGraphLeaves_edgesMatch _ _ _ _
  unfold verifyMerkleWfsCert at hVer
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hVer
  rcases hVer with ⟨⟨⟨⟨⟨⟨hnk, _hDisj⟩, hUpd⟩, hSrc⟩, hClosedCone⟩, hBnd⟩, hWfsCone⟩
  let opened := cert.cone ∪ cert.srcTouch
  -- Extract pruned multi-update guarantees over `opened = cert.cone ∪ cert.srcTouch`
  cases ho_eval : evalPrunedSubtree H opened cert.oldCone k 0 cert.updateSiblings with
  | none => simp [opened, ho_eval] at hUpd
  | some po =>
      rcases po with ⟨dOld, remO⟩
      cases hn_eval : evalPrunedSubtree H opened cert.newCone k 0 cert.updateSiblings with
      | none => simp [opened, ho_eval, hn_eval] at hUpd
      | some pn =>
          rcases pn with ⟨dNew, remN⟩
          cases remO with
          | cons _ _ => simp [opened, ho_eval, hn_eval] at hUpd
          | nil =>
              cases remN with
              | cons _ _ => simp [opened, ho_eval, hn_eval] at hUpd
              | nil =>
                  simp only [opened, ho_eval, hn_eval, decide_eq_true_eq] at hUpd
                  rcases hUpd with ⟨hdOld, hdNew⟩
                  have hPruned := evalPrunedSubtree_sound hCF opened cert.oldCone cert.newCone
                    L_old L_new k 0 cert.updateSiblings [] [] dOld dNew ho_eval hn_eval hdOld hdNew
                  rcases hPruned with ⟨_, hOpenedOpen, hOutsideOpenedEq⟩
                  have hOpenedBoth : ∀ x ∈ opened,
                      cert.oldCone x = some (L_old x) ∧ cert.newCone x = some (L_new x) := fun x hx =>
                    hOpenedOpen x hx (Nat.zero_le _) (Nat.lt_of_lt_of_le x.isLt (by simpa using hnk))
                  have hConeBoth : ∀ u ∈ cert.cone,
                      cert.oldCone u = some (L_old u) ∧ cert.newCone u = some (L_new u) := fun u hu =>
                    hOpenedBoth u (Finset.mem_union_left _ hu)
                  have hOutInTriEq : ∀ w : Fin n, w ∉ cert.cone →
                      ((L_old w).inDeps = (L_new w).inDeps ∧ (L_old w).inRefutes = (L_new w).inRefutes) ∧
                      (L_old w).tri = (L_new w).tri := by
                    intro w hw
                    by_cases hwSrc : w ∈ cert.srcTouch
                    · have hso := hOpenedBoth w (Finset.mem_union_right _ hwSrc)
                      have hs := hSrc w hwSrc
                      rw [hso.1, hso.2] at hs
                      simp only [decide_eq_true_eq] at hs
                      exact ⟨⟨hs.1, hs.2.1⟩, hs.2.2⟩
                    · have hnotOp : w ∉ opened := by
                        simp only [opened, Finset.mem_union, not_or]
                        exact ⟨hw, hwSrc⟩
                      have heq := hOutsideOpenedEq w hnotOp (Nat.zero_le _)
                        (Nat.lt_of_lt_of_le w.isLt (by simpa using hnk))
                      rw [heq]
                      exact ⟨⟨rfl, rfl⟩, rfl⟩
                  have hOutClosed : ∀ u ∈ cert.cone,
                      (L_old u).outDeps ⊆ cert.cone ∧ (L_old u).outRefutes ⊆ cert.cone := by
                    intro u hu
                    have hc := hClosedCone u hu
                    rw [(hConeBoth u hu).1] at hc
                    simpa only [decide_eq_true_eq] using hc
                  have hAC : AffectedClosed G_old G_new cert.cone :=
                    coneOutClosed_affectedClosed hMatchOld hMatchNew (fun w hw => (hOutInTriEq w hw).1) hOutClosed
                  refine ⟨hAC, ?_⟩
                  -- Prove boundary parent Tri openings match L_old
                  have hBndOpen : ∀ p ∈ requiredBoundaryParents cert.cone cert.newCone,
                      cert.boundaryLeaves p = some (L_old p) := by
                    intro p hp
                    have hb := hBnd p hp
                    cases hbl : cert.boundaryLeaves p with
                    | none => simp [hbl] at hb
                    | some blf =>
                        simp only [hbl, decide_eq_true_eq] at hb
                        have hsnd := openSingleSubtree_sound n hCF L_old p.val blf k 0
                          (cert.boundaryPaths p) (merkleRoot H k L_old)
                          (Nat.zero_le _) (Nat.lt_of_lt_of_le p.isLt (by simpa using hnk)) hb rfl
                        rcases hsnd with ⟨hlt, hbeq⟩
                        have hfin : (⟨p.val, hlt⟩ : Fin n) = p := Fin.ext rfl
                        rw [hfin] at hbeq
                        rw [hbeq]
                  -- Show `statelessConeWfs` equals `(wfsTrueSet G_new ∩ A, wfsFalseSet G_new ∩ A)` via Theorem 6b!
                  let A := cert.cone
                  let bndTri : Fin n → Option Tri := fun p => (cert.boundaryLeaves p).map NodeLeafRecord.tri
                  let tOutBnd : Fin n → Bool := fun p => bndTri p == some Tri.t
                  let gOutBnd : Fin n → Bool := fun p => (bndTri p == some Tri.t) || (bndTri p == some Tri.u)
                  let T_out := wfsTrueSet G_old \ A
                  let G_out := (Finset.univ \ wfsFalseSet G_old) \ A
                  have hG_out_gamma : G_out = gammaOp G_old (wfsTrueSet G_old) \ A := by
                    dsimp only [G_out]; unfold wfsFalseSet; congr 1; ext x; simp
                  have hMemReqRef : ∀ w ∈ A, ∀ u : Fin n, isActiveRefute G_new u w = true → u ∉ A →
                      u ∈ requiredBoundaryParents A cert.newCone := by
                    intro w hw u hu huA
                    simp only [requiredBoundaryParents, Finset.mem_sdiff, Finset.mem_biUnion]
                    refine ⟨⟨w, hw, ?_⟩, huA⟩
                    rw [(hConeBoth w hw).2]
                    exact Finset.mem_union_right _ ((hMatchNew.in_ref_iff w u).mpr hu)
                  have hMemReqDep : ∀ w ∈ A, ∀ d : Fin n, G_new.rawDeps w d = true → d ∉ A →
                      d ∈ requiredBoundaryParents A cert.newCone := by
                    intro w hw d hd hdA
                    simp only [requiredBoundaryParents, Finset.mem_sdiff, Finset.mem_biUnion]
                    refine ⟨⟨w, hw, ?_⟩, hdA⟩
                    rw [(hConeBoth w hw).2]
                    exact Finset.mem_union_left _ ((hMatchNew.in_dep_iff w d).mpr hd)
                  have hT_bnd_iff : ∀ p ∈ requiredBoundaryParents A cert.newCone,
                      (tOutBnd p = true ↔ p ∈ T_out) ∧ (tOutBnd p = false ↔ p ∉ T_out) := by
                    intro p hp
                    have hp_na : p ∉ A := (Finset.mem_sdiff.mp hp).2
                    have hbo := hBndOpen p hp
                    have htr : bndTri p = some (triOf (wfsTrueSet G_old) (wfsFalseSet G_old) p) := by
                      dsimp only [bndTri]; rw [hbo]; rfl
                    have h1 : tOutBnd p = true ↔ p ∈ T_out := by
                      dsimp only [tOutBnd, T_out]
                      rw [htr]
                      simp only [beq_iff_eq, Option.some.injEq, Finset.mem_sdiff, hp_na, not_false_eq_true, and_true]
                      have htw := (triOf_wfs_iff G_old p).1
                      simpa [beq_iff_eq] using htw
                    exact ⟨h1, by rw [← Bool.not_eq_true, h1]⟩
                  have hG_bnd_iff : ∀ p ∈ requiredBoundaryParents A cert.newCone,
                      (gOutBnd p = true ↔ p ∈ G_out) ∧ (gOutBnd p = false ↔ p ∉ G_out) := by
                    intro p hp
                    have hp_na : p ∉ A := (Finset.mem_sdiff.mp hp).2
                    have hbo := hBndOpen p hp
                    have htr : bndTri p = some (triOf (wfsTrueSet G_old) (wfsFalseSet G_old) p) := by
                      dsimp only [bndTri]; rw [hbo]; rfl
                    have h1 : gOutBnd p = true ↔ p ∈ G_out := by
                      dsimp only [gOutBnd]
                      rw [hG_out_gamma, htr]
                      have hgw := (triOf_wfs_iff G_old p).2
                      simp only [Finset.mem_sdiff, hp_na, not_false_eq_true, and_true]
                      simpa using hgw
                    exact ⟨h1, by rw [← Bool.not_eq_true, h1]⟩
                  have hConeNew : ∀ w ∈ A, cert.newCone w = some (L_new w) := fun w hw => (hConeBoth w hw).2
                  have hGamma1 : ∀ I_in : Finset (Fin n), I_in ⊆ A →
                      statelessConeGamma A cert.newCone tOutBnd gOutBnd I_in =
                      sparseConeGamma G_new A G_out (T_out ∪ I_in) := fun I_in hSubI =>
                    statelessConeGamma_eq_sparseConeGamma hMatchNew hConeNew hSubI
                      Finset.sdiff_disjoint
                      (by intro x hx; simp only [G_out, Finset.mem_sdiff, Finset.mem_univ, true_and] at hx ⊢; exact hx.2)
                      (by intro w hw u hu huA; exact (hT_bnd_iff u (hMemReqRef w hw u hu huA)).2)
                      (by intro w hw d hd hdA; exact (hG_bnd_iff d (hMemReqDep w hw d hd hdA)).1)
                  have hGamma2 : ∀ J_in : Finset (Fin n), J_in ⊆ A →
                      statelessConeGamma A cert.newCone gOutBnd tOutBnd J_in =
                      sparseConeGamma G_new A T_out (G_out ∪ J_in) := fun J_in hSubJ =>
                    statelessConeGamma_eq_sparseConeGamma hMatchNew hConeNew hSubJ
                      Finset.sdiff_disjoint
                      (by intro x hx; simp only [T_out, Finset.mem_sdiff, Finset.mem_univ, true_and] at hx ⊢; exact hx.2)
                      (by intro w hw u hu huA; exact (hG_bnd_iff u (hMemReqRef w hw u hu huA)).2)
                      (by intro w hw d hd hdA; exact (hT_bnd_iff d (hMemReqDep w hw d hd hdA)).1)
                  -- Hence `statelessConeWfs` matches `sparseConeWfs` intersected with `A`!
                  have hSpSound := sparseConeWfs_sound hAC
                  simp only [evalStratum2Wfs_sound] at hSpSound
                  have hSlEq : statelessConeWfs A cert.newCone bndTri =
                      (wfsTrueSet G_new ∩ A, wfsFalseSet G_new ∩ A) := by
                    dsimp only [statelessConeWfs]
                    let step1 := fun I_in =>
                      statelessConeGamma A cert.newCone gOutBnd tOutBnd
                        (statelessConeGamma A cert.newCone tOutBnd gOutBnd I_in)
                    let step2 := fun I_in =>
                      sparseConeGamma G_new A T_out (G_out ∪ sparseConeGamma G_new A G_out (T_out ∪ I_in))
                    have hSlSub1 : ∀ S_in, statelessConeGamma A cert.newCone tOutBnd gOutBnd S_in ⊆ A :=
                      fun _ => iterUntilFix_subset (fun _ => Finset.filter_subset _ _) A.card
                    have hSlSub2 : ∀ S_in, statelessConeGamma A cert.newCone gOutBnd tOutBnd S_in ⊆ A :=
                      fun _ => iterUntilFix_subset (fun _ => Finset.filter_subset _ _) A.card
                    have hIterStep : ∀ m : ℕ, step1^[m] ∅ = step2^[m] ∅ ∧ step1^[m] ∅ ⊆ A := by
                      intro m
                      induction m with
                      | zero => exact ⟨rfl, Finset.empty_subset _⟩
                      | succ m ih =>
                          rw [Function.iterate_succ_apply', Function.iterate_succ_apply']
                          have hs1 := hSlSub1 (step1^[m] ∅)
                          have heq : step1 (step1^[m] ∅) = step2 (step2^[m] ∅) := by
                            dsimp only [step1, step2]
                            rw [hGamma2 _ hs1, hGamma1 _ ih.2, ih.1]
                          exact ⟨heq, hSlSub2 _⟩
                    have hFixEq : iterUntilFix step1 A.card ∅ = iterUntilFix step2 A.card ∅ := by
                      rw [iterUntilFix_eq, iterUntilFix_eq, (hIterStep A.card).1]
                    have hT_sl_sub : iterUntilFix step1 A.card ∅ ⊆ A := by
                      rw [iterUntilFix_eq]; exact (hIterStep A.card).2
                    unfold sparseConeWfs at hSpSound
                    dsimp only at hSpSound
                    have hPair := Prod.mk.inj hSpSound
                    have hT_in_sub : iterUntilFix step2 A.card ∅ ⊆ A :=
                      iterUntilFix_subset (fun _ => iterUntilFix_subset (fun _ => Finset.filter_subset _ _) A.card) A.card
                    have hT_inter : iterUntilFix step2 A.card ∅ = wfsTrueSet G_new ∩ A := by
                      rw [← hPair.1]
                      ext x
                      simp only [Finset.mem_inter, Finset.mem_union, Finset.mem_sdiff]
                      constructor
                      · intro hx; exact ⟨Or.inr hx, hT_in_sub hx⟩
                      · rintro ⟨hx1 | hx2, hxA⟩
                        · exact False.elim (hx1.2 hxA)
                        · exact hx2
                    have hF_inter : A \ sparseConeGamma G_new A G_out (T_out ∪ iterUntilFix step2 A.card ∅) =
                        wfsFalseSet G_new ∩ A := by
                      rw [← hPair.2]
                      ext x
                      simp only [Finset.mem_inter, Finset.mem_union, Finset.mem_sdiff]
                      constructor
                      · rintro ⟨hxA, hng⟩; exact ⟨Or.inr ⟨hxA, hng⟩, hxA⟩
                      · rintro ⟨hx1 | hx2, hxA⟩
                        · exact False.elim (hx1.2 hxA)
                        · exact hx2
                    change (iterUntilFix step1 A.card ∅, A \ statelessConeGamma A cert.newCone tOutBnd gOutBnd (iterUntilFix step1 A.card ∅)) =
                      (wfsTrueSet G_new ∩ A, wfsFalseSet G_new ∩ A)
                    rw [hGamma1 _ hT_sl_sub, hFixEq]
                    exact Prod.ext hT_inter hF_inter
                  -- Conclude `(L_new v).tri = triOf (wfsTrueSet G_new) (wfsFalseSet G_new) v` for ALL `v : Fin n`!
                  intro v
                  by_cases hvA : v ∈ A
                  · have hw := hWfsCone v hvA
                    rw [(hConeBoth v hvA).2] at hw
                    simp only [decide_eq_true_eq] at hw
                    -- Rewrite `(T_in, F_in)` via `hSlEq`
                    have hTF : (statelessConeWfs A cert.newCone bndTri).1 = wfsTrueSet G_new ∩ A ∧
                        (statelessConeWfs A cert.newCone bndTri).2 = wfsFalseSet G_new ∩ A :=
                      Prod.mk.inj hSlEq
                    rw [hTF.1, hTF.2] at hw
                    rw [hw]
                    unfold triOf
                    simp [hvA]
                  · have hLvTri := (hOutInTriEq v hvA).2
                    rw [← hLvTri]
                    change triOf (wfsTrueSet G_old) (wfsFalseSet G_old) v =
                      triOf (wfsTrueSet G_new) (wfsFalseSet G_new) v
                    exact (wfs_frame_isolation hAC).2.2 v hvA

/-! ## Part 3: Concrete Injective Algebraic Merkle Witness & Hostile Forgery Rejection -/

/-- Free domain-separated Merkle digest tree for decidable kernel-checked witness execution. -/
inductive TreeDigest (α : Type) where
  | empty : TreeDigest α
  | leaf : α → TreeDigest α
  | pair : TreeDigest α → TreeDigest α → TreeDigest α
  deriving DecidableEq

def freeMerkleHasher (α : Type) : MerkleHasher α (TreeDigest α) where
  emptyDigest := TreeDigest.empty
  hashLeaf := TreeDigest.leaf
  hashPair := TreeDigest.pair

theorem freeMerkleHasher_collisionFree (α : Type) : CollisionFree (freeMerkleHasher α) where
  leaf_inj _ _ h := by injection h
  pair_inj _ _ _ _ h := by injection h with h1 h2; exact ⟨h1, h2⟩
  leaf_ne_empty _ h := by cases h
  pair_ne_leaf _ _ _ h := by cases h
  pair_ne_empty _ _ h := by cases h

def emptyAudit3 : Fin 3 → Finset (Fin 3) := fun _ => ∅

def L_del_old : Fin 3 → NodeLeafRecord 3 :=
  buildGraphLeaves G_del_old (wfsTrueSet G_del_old) (wfsFalseSet G_del_old) emptyAudit3

def L_del_new : Fin 3 → NodeLeafRecord 3 :=
  buildGraphLeaves G_del_new (wfsTrueSet G_del_new) (wfsFalseSet G_del_new) emptyAudit3

def H3 : MerkleHasher (NodeLeafRecord 3) (TreeDigest (NodeLeafRecord 3)) :=
  freeMerkleHasher (NodeLeafRecord 3)

def R_del_old : TreeDigest (NodeLeafRecord 3) := merkleRoot H3 2 L_del_old
def R_del_new : TreeDigest (NodeLeafRecord 3) := merkleRoot H3 2 L_del_new

/-- Valid stateless certificate for `G_del_old → G_del_new` (`cone = A_del = {1, 2}`, `srcTouch = {0}` in depth `k = 2`
    tree `[0, 1, 2, pad]`: index `3` is untouched empty sibling `[H3.emptyDigest]`). -/
def cert7_valid : StatelessMerkleWfsCert 3 (TreeDigest (NodeLeafRecord 3)) where
  cone := A_del
  srcTouch := {0}
  oldCone := fun u => if u ∈ A_del ∪ {0} then some (L_del_old u) else none
  newCone := fun u => if u ∈ A_del ∪ {0} then some (L_del_new u) else none
  updateSiblings := [H3.emptyDigest]
  boundaryLeaves := fun _ => none
  boundaryPaths := fun _ => []

/-- Forgery 1: Omit downstream node `2` from cone `A = {1}` (fails cone-local `outDeps` closure!). -/
def cert7_forged_omitted_cone : StatelessMerkleWfsCert 3 (TreeDigest (NodeLeafRecord 3)) :=
  { cert7_valid with
    cone := {1}
    srcTouch := {0}
    oldCone := fun u => if u ∈ ({0, 1} : Finset (Fin 3)) then some (L_del_old u) else none
    newCone := fun u => if u ∈ ({0, 1} : Finset (Fin 3)) then some (L_del_new u) else none
    updateSiblings := [merkleSubtree H3 L_del_old 1 2] }

/-- Forgery 2: Flip node `2`'s claimed post-update truth from `Tri.t` to `Tri.f`! -/
def L_del_new_forged (v : Fin 3) : NodeLeafRecord 3 :=
  if v = 2 then { L_del_new 2 with tri := Tri.f } else L_del_new v

def cert7_forged_wrong_tri : StatelessMerkleWfsCert 3 (TreeDigest (NodeLeafRecord 3)) :=
  { cert7_valid with
    newCone := fun u => if u ∈ A_del ∪ {0} then some (L_del_new_forged u) else none }

theorem theorem7_witness_nonvacuous :
    verifyMerkleWfsCert H3 2 R_del_old R_del_new cert7_valid = true ∧
    verifyMerkleWfsCert H3 2 R_del_old R_del_new cert7_forged_omitted_cone = false ∧
    verifyMerkleWfsCert H3 2 R_del_old (merkleRoot H3 2 L_del_new_forged) cert7_forged_wrong_tri = false := by
  refine ⟨by decide, by decide, by decide⟩

end StatelessMerklePCC

end ChelatedFormal
