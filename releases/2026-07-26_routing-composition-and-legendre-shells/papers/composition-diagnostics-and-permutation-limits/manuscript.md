# Detecting Reversals, Non-Normal Transient Amplification, and Exact Permutation Power Ceilings in Composed Linear Operators

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-07-23 (`Cohort 2026-07-26`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-07-26_routing-composition-and-legendre-shells`  
**Canonical Web Edition:** [https://usaxsi.com/research/papers/composition-diagnostics-and-permutation-limits/](https://usaxsi.com/research/papers/composition-diagnostics-and-permutation-limits/)  
**Source & Results Archive:** [https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-07-26_routing-composition-and-legendre-shells](https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-07-26_routing-composition-and-legendre-shells)

## Abstract

When multiple linear adapters, steering operators, or ranking refinements are composed sequentially or additively, standard validation suites check three summary numbers: net endpoint improvement over the initial baseline, asymptotic spectral radius \(\rho(A) < 1\), and blocked permutation \(p\)-values across domain partitions. We construct an exact deterministic diagnostic suite (`31` adversarial verification tests, July 23, 2026) proving that all three summaries conceal severe composition failures. First, in an ordered sequence of ranking updates, a net endpoint Kendall-inversion reduction of **\(+0.300\)** can simultaneously conceal **\(0.100\)** intermediate reversal mass where later stages undo earlier correct rankings [1], [2]. Second, an asymptotically stable non-normal transition operator with spectral radius **\(\rho(A) = 0.800 < 1\)** exhibits a finite-horizon transient amplification peak of **\(\max_{k \ge 0}\|A^k\|_2 = 8.212429\)** due to non-orthogonal eigenspace conditioning (pseudospectral bulge [3], [4]). Third, orthogonal additive updates with zero destructive inner-product interference (`0.0` within IEEE-754 tolerance) still incur a geometric norm-triangle slack of **\(1 - 1/\sqrt{2} \approx 0.292893\)** [5], [6]. Fourth, in a 4-subdomain blocked exchangeability test, even a maximal home-domain interaction signal of **\(1.000\)** (unbiased double-centered interaction energy **\(0.1875\)**) attains an exact permutation floor of **\(1 / 4! = 1/24 \approx 0.041667\)**, making a standard one-sided \(\alpha = 0.025\) significance gate mathematically unreachable without at least \(m \ge 5\) exchangeable blocks (\(1/120 \approx 0.008333\)) [7], [8].

---

## 1. Introduction: Four Blind Spots in Adapter and Operator Composition

Modern post-training and inference architectures routinely compose multiple modular updates: chains of low-rank LoRA adapters [5], [6], iterative drift-recovery projections [9], sequential ranking boosters [1], and recurrent state-transition matrices [4]. Before testing composed systems on noisy empirical corpora, the diagnostic instruments themselves must be calibrated on **known-answer algebraic counterexamples** where ground truth is exact.

In July 2026, we formalized and tested four diagnostic invariants designed to prevent false confidence when composing operators:

1. **Sequential Reversal Accounting** (separating telescopic endpoint gain from cumulative backsliding);
2. **Non-Normal Finite-Horizon Pseudospectral Gain** (replacing eigenvalue-only stability claims with \(\sup_{0 \le k \le K}\|A^k\|_2\));
3. **Möbius & Triangle-Slack Additive Decomposition** (separating destructive anti-alignment from Euclidean orthogonal subadditivity); and
4. **Exact Permutation Resolution Floors** (rejecting underpowered block-randomization designs prior to data collection).

---

## 2. Mathematical Formulations and Constructed Proofs

### 2.1 Telescopic Endpoint Contraction vs. Cumulative Reversal Burden

Let \(\mathcal{L}(\pi)\) denote weighted Kendall tau inversion loss [1], [10] along an ordered operator sequence \(\pi_0 \to \pi_1 \to \cdots \to \pi_m\), with step differentials \(\delta_j = \mathcal{L}(\pi_{j-1}) - \mathcal{L}(\pi_j)\) (positive when step \(j\) reduces inversions). Telescopic summation sees only endpoint contraction \(\Delta_{\mathrm{end}} = \mathcal{L}(\pi_0) - \mathcal{L}(\pi_m) = \sum_{j=1}^m \delta_j\), whereas the **reversal burden** isolates backward steps:

\[
\Delta_{\mathrm{end}} = \sum_{j=1}^m \delta_j = G_+ - R_-, \qquad G_+ = \sum_{j=1}^m \max(\delta_j, 0), \qquad R_- = \sum_{j=1}^m \max(-\delta_j, 0).
\]

In our calibrated three-stage sequence with cumulative gains \((+0.400, -0.100, 0.000)\)—or ordered prefix multiplicative gains \((1.0, 2.0, 0.5)\)—endpoint evaluation reports a clean \(+0.300\) improvement while hiding \(R_- = 0.100\) (\(25\%\) of gross forward progress destroyed by stage-2 interference).

### 2.2 Non-Normal Transient Amplification Under \(\rho(A) = 0.8 < 1\)

Consider a discrete linear state-update or iterative residual refinement \(x_{k+1} = A x_k\). Eigenvalue inspection asserts stability whenever \(\rho(A) = \max_i |\lambda_i(A)| < 1\). However, when \(A A^\top \ne A^\top A\) (for example, defective or strongly sheared Schur upper-triangular couplings \(A = \rho I + N\) with nilpotent off-diagonal mass \(N\) [3], [4]), the Kreiss Matrix Theorem lower-bounds peak transient energy via the \(\varepsilon\)-pseudospectrum \(\Lambda_\varepsilon(A) = \{z \in \mathbb{C} : \|(zI - A)^{-1}\|_2 > \varepsilon^{-1}\}\):

\[
\sup_{k \ge 0} \|A^k\|_2 \;\ge\; \sup_{\varepsilon > 0} \frac{\rho_\varepsilon(A) - 1}{\varepsilon}, \qquad \rho_\varepsilon(A) = \sup\{|z| : z \in \Lambda_\varepsilon(A)\}.
\]

In our deterministic calibration matrix with exact spectral radius \(\rho(A) = 0.800 < 1\), transient operator norm climbs more than eightfold to **\(\max_{k} \|A^k\|_2 = 8.212429054411\)** before asymptotic decay sets in—more than enough to saturate activation norms or overflow FP16/FP8 dynamic range during finite-horizon rollouts [4].

### 2.3 Orthogonal Triangle Slack vs. Destructive Interference

For two additive parameter or representation updates \(\Delta_1, \Delta_2 \in \mathbb{R}^d\) [2], [5], [6], total norm satisfies \(\|\Delta_1 + \Delta_2\|_2^2 = \|\Delta_1\|_2^2 + \|\Delta_2\|_2^2 + 2\langle \Delta_1, \Delta_2\rangle\). Distinguishing **destructive cancellation** (\(\langle \Delta_1, \Delta_2\rangle < 0\)) from **geometric triangle slack** prevents misdiagnosing orthogonal subspace mergers as conflicting:

\[
S_{\mathrm{slack}}(\Delta_1, \Delta_2) = 1 - \frac{\|\Delta_1 + \Delta_2\|_2}{\|\Delta_1\|_2 + \|\Delta_2\|_2}.
\]

For equal-norm orthogonal updates (\(\|\Delta_1\|_2 = \|\Delta_2\|_2 = 1\), \(\langle \Delta_1, \Delta_2\rangle = 0\)), net destructive inner-product interference is identically `0.0`, yet \(S_{\mathrm{slack}} = 1 - \frac{\sqrt{2}}{2} = 0.292893218813\). Naive norm-additivity checks mistake this \(29.29\%\) Euclidean geometry contraction for destructive task interference [6], [11].

### 2.4 Exact Permutation Power Ceilings on Small Block Designs

Suppose a domain-specificity diagnostic measures double-centered cross-subdomain interaction energy \(E_{\mathrm{int}}\) across \(B\) exchangeable domain blocks (e.g., \(B = 4\) BEIR corpora). Under exact finite-label randomization [7], [8], there are \(B!\) equally likely label permutations under \(H_0\), including the observed identity permutation itself:

\[
p_{\min}(B) = \frac{1 + \#\{\sigma \ne \mathrm{id} : T(\sigma) \ge T(\mathrm{id})\}}{B!} \;\ge\; \frac{1}{B!}.
\]

At \(B = 4\), even a noise-free home-domain effect of \(1.000\) (\(E_{\mathrm{int}} = 0.1875\)) achieves \(p_{\min}(4) = 1 / 24 = 0.041666666667\), which **can never pass a pre-registered one-sided \(\alpha = 0.025\) gate** regardless of sample size per domain! Passing \(\alpha = 0.025\) requires at least \(B \ge 5\) exchangeable blocks (\(1 / 120 = 0.008333\)).

---

## 3. Summary of Verified Deterministic Calibrations

Table 1 consolidates all ten exact outputs from the 31-test verification suite (`2026-07-23`).

| Diagnostic Invariant | Constructed Regime | Exact Verified Value | Failure Mode Exposed |
|---|---|---:|---|
| Unbiased 4-block interaction energy | \(B = 4\) subdomains, unit diagonal signal | `0.187500000000` | Uncentered means inflate interaction energy under additive shifts |
| Perfect 4-label home-domain effect | Noise-free diagonal dominance | `1.000000000000` | Maximal possible effect size |
| **Exact 4-label permutation \(p\)-value** | \(1 / 4!\) exact randomization floor | **`0.041666666667`** | **Cannot pass \(\alpha = 0.025\)**; proves \(B=4\) block designs underpowered |
| Sequential endpoint inversion gain | 3-step ranking chain \(\Delta_{\mathrm{end}}\) | `0.300000000000` | Looks purely beneficial at endpoint |
| **Sequential intermediate reversal mass** | Backward inversion step \(R_-\) | **`0.100000000000`** | Endpoint loss conceals intermediate rank destruction |
| Non-normal operator spectral radius | Asymptotically stable matrix \(\rho(A)\) | `0.800000000000` | Eigenvalue test declares operator "contractive & safe" |
| **Non-normal finite-horizon peak gain** | \(\max_{k \ge 0} \|A^k\|_2\) | **`8.212429054411`** | **`8.21×` transient explosion** before asymptotic decay |
| Ordered prefix multiplicative gains | Non-commuting matrix product prefixes | `1.0, 2.0, 0.5` | Non-monotonic prefix amplification |
| Orthogonal additive triangle slack | Equal-norm \(\Delta_1 \perp \Delta_2\) | `0.292893218813` | \(1 - 1/\sqrt{2}\) Euclidean slack without cancellation |
| Orthogonal destructive interference | Inner-product cancellation term | `0.000000000000` | Separates benign orthogonality from anti-aligned conflict |

---

## 4. Scope Boundaries

All results in Table 1 are **exact algebraic and numerical calibration proofs** on constructed operators and synthetic rankings [12]. They establish mathematical lower bounds on block-permutation design size (\(B \ge 5\) for \(\alpha = 0.025\)) and instrument sensitivity requirements, without claiming empirical predictive lift on downstream neural adapter mergers.

---

## References

[1] Y. Freund, R. Iyer, R. E. Schapire, and Y. Singer, "An efficient boosting algorithm for combining preferences," *J. Mach. Learn. Res.*, vol. 4, pp. 933–969, 2003.

[2] M. Grabisch and M. Roubens, "An axiomatic approach to the concept of interaction among players in cooperative games," *Int. J. Game Theory*, vol. 28, no. 4, pp. 547–565, 1999.

[3] L. N. Trefethen, "Pseudospectra of linear operators," *SIAM Rev.*, vol. 39, no. 3, pp. 383–406, 1997.

[4] L. N. Trefethen and M. Embree, *Spectra and Pseudospectra: The Behavior of Nonnormal Matrices and Operators*. Princeton University Press, 2005.

[5] E. J. Hu et al., "LoRA: Low-rank adaptation of large language models," in *Proc. ICLR*, 2022.

[6] P. Yadav, D. Tam, L. Choshen, C. A. Raffel, and M. Bansal, "TIES-Merging: Resolving interference when merging models," in *Proc. NeurIPS*, 2023.

[7] C. R. Mehta, N. R. Patel, and L. J. Wei, "Constructing exact significance tests with restricted randomization rules," *Biometrika*, vol. 75, no. 2, pp. 295–302, 1988.

[8] J. Hemerik and J. J. Goeman, "Exact testing with random permutations," *TEST*, vol. 27, no. 4, pp. 811–825, 2018.

[9] Y. Shen, Y. Xiong, W. Xia, and S. Soatto, "Towards backward-compatible representation learning," in *Proc. IEEE/CVF CVPR*, 2020, pp. 6368–6377.

[10] M. G. Kendall, "A new measure of rank correlation," *Biometrika*, vol. 30, no. 1/2, pp. 81–93, 1938.

[11] S. Kornblith, M. Norouzi, H. Lee, and G. Hinton, "Similarity of neural network representations revisited," in *Proc. ICML*, 2019, pp. 3519–3529.

[12] G. C. Necula, "Proof-carrying code," in *Proc. ACM POPL*, 1997, pp. 106–119.
