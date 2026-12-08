# Two Leading Distance Shells and Floating-Point FFT Tie Symmetry Breaking in Eight-Layer Legendre Binary Codes

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-07-26 (`Cohort 2026-07-26`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-07-26_routing-composition-and-legendre-shells`  
**Canonical Web Edition:** [https://usaxsi.com/research/papers/two-leading-shells-and-decoder-ties/](https://usaxsi.com/research/papers/two-leading-shells-and-decoder-ties/)  
**Source & Results Archive:** [https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-07-26_routing-composition-and-legendre-shells](https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-07-26_routing-composition-and-legendre-shells)

## Abstract

Structured bipolar codebooks built by composing an ideal cyclic Legendre sequence of prime length \(p \equiv 3 \pmod 4\) [1], [2] with a first-order Reed–Muller outer mask family \(\mathrm{RM}(1, 3)\) [3] yield \(32p\) codewords of blocklength \(8p\) partitioned into two phase-signature types (\(16p\) codewords per type) executable via cyclic fast Fourier correlation [4]. Determining the exact fixed-noise binary-symmetric-channel (\(q \in (0, 1/2)\)) type-confusion asymptotic requires both the complete wrong-type Hamming distance spectrum and explicit tie-breaking semantics. For all primes \(p > 7\) with \(p \equiv 3 \pmod 4\), we prove algebraically that the \(16p\) wrong-type competitors partition into **exactly seven Hamming distance shells** and that the leading wrong-type error union is governed by **two adjacent shells** rather than one: **\(56\)** balanced-mask aligned competitors at minimum distance \(d_1 = (7p - 1)/2\) and **\(8\)** constant-mask aligned competitors at \(d_2 = (7p + 7)/2 = d_1 + 4\), whose even parity \(d_2/2 = d_1/2 + 2\) combines central-binomial growth \(2^4\) with flip weight \([q(1-q)]^2\) to contribute an exact non-vanishing asymptotic ratio of **\(\frac{8}{56}[4q(1-q)]^2 = \frac{[4q(1-q)]^2}{7}\)** (\(0.058514\) at \(q = 0.20\)) alongside **five leading pairwise overlap classes** (\(84 + 1344 + 112 + 448 + 28 = 2{,}016\) unordered pairs). Under a deterministic lowest-type-ID tie rule and a \(50/50\) prior over types, exact-Hamming decoding achieves an asymptotic inclusive-ratio factor of **\(\frac{1}{2(1-q)}\)** (\(5/8 = 0.625\) at \(q = 0.20\)). Crucially, our executable numerical falsifier (`code/verify_legendre_shells.py`) uncovered a **production-path tie-symmetry failure**: across all **\(336\)** constructed leading midpoint observations at \(p \in \{11, 19, 31\}\), integer Hamming and direct dot-product decoders preserved **\(336 / 336\) (\(100\%\))** exact cross-type ties, whereas normalized double-precision floating-point FFT correlation broke exact midpoint symmetry via IEEE-754 roundoff perturbations (\(\sim 10^{-16}\text{--}10^{-14}\)), preserving only \(117 / 336\) ties in the Rader/normalized-FFT pipeline.

---

## 1. Introduction: Exact Combinatorics Meets IEEE-754 FFT Roundoff

Concatenated and product-like algebraic codes combining two-level cyclic pseudorandom sequences (Legendre / quadratic-residue sequences [1], [2], [5]) with Walsh–Hadamard or first-order Reed–Muller sign masks [3], [6] appear across spread-spectrum signaling, structured holographic associative memories, and prime-ring discrete routing substrates [4]. Because cyclic correlation over \(\mathbb{Z}_p\) diagonalizes in the discrete Fourier basis, correlation decoders routinely evaluate inner products via floating-point Fast Fourier Transforms (FFTs) rather than exact integer accumulation [4], [7].

Two subtle mathematical traps arise when analyzing the error rate of such banks on a Binary Symmetric Channel \(\mathrm{BSC}(q)\) with crossover probability \(q \in (0, 1/2)\) [8]:

1. **Parity-Ceiling Sub-Shell Contribution:** For \(p \equiv 3 \pmod 4\), minimum distance \(d_1 = (7p-1)/2\) is even, and the secondary aligned shell at \(d_2 = d_1 + 4\) requires only two additional bit flips to reach its midpoint \(d_2/2 = d_1/2 + 2\). Because \(\binom{d_1+4}{d_1/2+2} / \binom{d_1}{d_1/2} \to 2^4 = 16\) as \(p \to \infty\), the secondary shell's tail probability scales as \([4q(1-q)]^2\) relative to Shell 1, altering the exact fixed-\(q\) leading constant by \(+\frac{[4q(1-q)]^2}{7}\)!
2. **Floating-Point Tie-Rule Unsoundness:** Analytic error corollaries at discrete Hamming midpoints depend on how exact correlation ties (\(\langle y, h_{\mathrm{true}}\rangle = \langle y, h_{\mathrm{comp}}\rangle\)) are broken. When an FFT decoder introduces \(\mathcal{O}(10^{-16})\) transcendental rounding asymmetry across distinct cyclic shifts, mathematical ties shatter pseudo-randomly, decoupling the numerical implementation from the exact-Hamming theorem [7], [9].

---

## 2. Code Construction and Complete Seven-Shell Wrong-Type Theorem

Fix a prime \(p > 7\) satisfying \(p \equiv 3 \pmod 4\), eight layer coordinates \(V = \mathbb{F}_2^3\) embedded as integers \(\{0, 1, \ldots, 7\} \subset \mathbb{Z}_p\), and two phase signatures \(\phi_0(x) = 0\) and \(\phi_1(x) = x\). Let \(c \in \{\pm 1\}^p\) be the bipolar Legendre carrier (\(c_0 = +1\) or convention-matched ideal quadratic-residue sequence [1], [2]) satisfying the two-valued cyclic autocorrelation:

\[
\langle c, R_a c\rangle = \begin{cases} p, & a \equiv 0 \pmod p, \\ -1, & a \not\equiv 0 \pmod p, \end{cases} \qquad d_H(z, w) = \frac{p - \langle z, w\rangle}{2}.
\]

Let \(\mathcal{M} = \{m_{u,b}(x) = (-1)^{u \cdot x + b} : u \in \mathbb{F}_2^3,\; b \in \mathbb{F}_2\} \cong \mathbb{F}_2^4\) be the 16-element \(\mathrm{RM}(1, 3)\) mask group [3], whose negative-sign weights \(k = |\{x \in V : m(x) = -1\}|\) take only three values: \(k = 0\) (\(1\) mask, \(+\mathbf{1}\)), \(k = 8\) (\(1\) mask, \(-\mathbf{1}\)), and \(k = 4\) (\(14\) balanced Walsh characters, splitting at any fixed layer \(a \in V\) into \(7\) masks with \(m(a) = +1\) and \(7\) with \(m(a) = -1\)). Each bank state is \(h_{t,s,m}(x, \cdot) = m(x)\,R_{\phi_t(x)+s}c \in \{\pm 1\}^{8p}\) for \(t \in \{0, 1\}\), \(s \in \mathbb{Z}_p\), \(m \in \mathcal{M}\) (\(32p\) total codewords).

By group-action isometry across shift and mask multiplication, every transmitted state shares the identical wrong-type Hamming distance spectrum relative to the \(16p\) states of the opposite type. Fix \(h_* = h_{0,0,\mathbf{1}}\). Because \(p > 7\), the eight residues \(\{0, \ldots, 7\}\) are distinct in \(\mathbb{Z}_p\):

- **Aligned Shifts (\(8\) shifts \(s \equiv -a \pmod p\), aligning layer \(a \in V\)):** If \(m(a) = +1\), the aligned layer contributes \(0\) Hamming errors and the remaining \(7\) unaligned layers contain \(k\) negative and \(7-k\) positive mask signs, giving \(d_+(k) = \frac{k(p-1) + (7-k)(p+1)}{2} = \frac{7p + 7 - 2k}{2}\). If \(m(a) = -1\), the aligned layer contributes \(p\) errors and the remaining \(7\) layers contain \(k-1\) negative signs, giving \(d_-(k) = p + \frac{(k-1)(p-1) + (8-k)(p+1)}{2} = \frac{9p + 9 - 2k}{2}\).
- **Unaligned Shifts (\(p - 8\) shifts aligning no layer):** All \(8\) layers have nonzero relative phase, giving \(d_0(k) = \frac{k(p-1) + (8-k)(p+1)}{2} = 4p + 4 - k\).

Evaluating \(k \in \{0, 4, 8\}\) yields all **seven exact wrong-type shells** totaling \(56 + 8 + 14(p-8) + (p-8) + (p-8) + 56 + 8 = 16p\) competitors, summarized in Table 1 and verified exhaustively by `code/verify_legendre_shells.py`.

| Shell Index | Alignment & Mask Class | Exact Hamming Distance \(d_i\) | Multiplicity | Flip Threshold \(\lceil d_i / 2\rceil\) (for \(p = 4m+3\)) | Asymptotic Role as \(p \to \infty\) |
|---:|---|---|---:|---:|---|
| **1 (Leading A)** | Aligned, \(m(a)=+1\), \(k=4\) | \((7p - 1)/2\) (even) | **`56`** | \((7p - 1)/4\) | **Primary leading term** (\(56\) words) |
| **2 (Leading B)** | Aligned, \(m(a)=+1\), \(k=0\) | \((7p + 7)/2 = d_1 + 4\) | **`8`** | \((7p + 7)/4 = d_1/2 + 2\) | **Secondary leading constant** (\(+[4q(1-q)]^2 / 7\)) |
| 3 | Unaligned, \(k=8\) (\(-\mathbf{1}\)) | \(4p - 4\) | \(p - 8\) | \(2p - 2\) | Exponentially suppressed (\(O(p e^{-c p})\)) |
| 4 | Unaligned, \(k=4\) (balanced) | \(4p\) | \(14(p - 8)\) | \(2p\) | Exponentially suppressed |
| 5 | Unaligned, \(k=0\) (\(+\mathbf{1}\)) | \(4p + 4\) | \(p - 8\) | \(2p + 2\) | Exponentially suppressed |
| 6 | Aligned, \(m(a)=-1\), \(k=4\) | \((9p + 1)/2\) | `56` | \((9p + 1)/4\) | Exponentially suppressed |
| 7 | Aligned, \(m(a)=-1\), \(k=8\) | \((9p - 7)/2\) | `8` | \((9p - 7)/4\) | Exponentially suppressed |

---

## 3. Two-Shell Leading Constant, Tie Semantics, and Non-Uniformity Near \(q \uparrow 1/2\)

Let \(B_p(q)\) denote the sum of inclusive tie-or-beat binomial tail probabilities over the **\(64\) leading competitors** (Shells 1 and 2):

\[
B_p(q) = 56\,\Pr\!\Bigl(\mathrm{Bin}(d_1, q) \ge \lceil d_1/2\rceil\Bigr) + 8\,\Pr\!\Bigl(\mathrm{Bin}(d_1 + 4, q) \ge \lceil d_1/2\rceil + 2\Bigr).
\]

Omitting Shell 2 drops the \(\frac{8}{56}[4q(1-q)]^2 = \frac{[4q(1-q)]^2}{7}\) asymptotic ratio (\(0.055810, 0.056876, 0.057483 \to 0.058514\) at \(q = 0.20\) for \(p = 11, 19, 31, \infty\)) and yields an incorrect fixed-\(q\) constant! Applying the Bonferroni inclusion-exclusion squeeze across all \(\binom{64}{2} = 2{,}016\) leading pairs—which partition into **five exact overlap orbits** of multiplicities \((84, 1344, 112, 448, 28)\) and disagreement intersections \(\{(3p-5)/2,\, (3p-1)/2,\, (3p+3)/2\}\), where pair-sum ratio \(S_{2,p}/B_p\) at \(q = 0.20\) decays as `0.290614`, `0.020267`, `0.000426`, and `9.58e-6` at \(p = 11, 19, 31, 43\) [8], [10]—yields \(\Pr(U_p^{\ge}) = B_p(q)(1 + o(1))\) for fixed \(q \in (0, 1/2)\).

Under an **exact-Hamming lowest-type-ID tie rule** (ties resolve to Type `0`, so Type-`0` truth requires strict competitor victory \(S_p(q)\) while Type-`1` truth fails on inclusive ties \(B_p(q)\)), averaging over a frozen \(50/50\) type prior yields:

\[
\frac{\Pr(\text{decoded type} \ne T)}{B_p(q)} = \frac{S_p(q) + B_p(q)}{2\,B_p(q)}(1 + o(1)) \;\xrightarrow{p \to \infty}\; \frac{1}{2}\!\left(\frac{q}{1-q} + 1\right) = \frac{1}{2(1 - q)},
\]

which equals exactly **\(5/8 = 0.625\)** at \(q = 0.20\). Notice also the **non-uniformity boundary** as \(q = 1/2 - \varepsilon \uparrow 1/2\): because Chernoff exponent \(I_q = -\frac{1}{2}\log(1 - 4\varepsilon^2) = 2\varepsilon^2 + O(\varepsilon^4)\) competes against \(O(p)\) unaligned shells, remainder ratio \(R_p(q)/B_p(q)\) at \(p = 4{,}691\) grows from \(5.55 \times 10^{-225}\) (\(q = 0.20\)) to \(8.34 \times 10^{-3}\) (\(q = 0.45\)) and \(6.93 \times 10^2\) (\(q = 0.49\); still \(1.06\) at \(p = 100{,}003\)), proving finite \(p = 4{,}691\) is **not** a near-half certificate.

---

## 4. Production-Path Falsification: Floating-Point FFT Breaks `219 / 336` Exact Midpoint Ties

To test whether a standard IEEE-754 `float64` FFT correlation decoder inherits the exact-Hamming tie corollary, we constructed all \(56\) Shell-1 midpoint test vectors for both truth types \(t \in \{0, 1\}\) across \(p \in \{11, 19, 31\}\) (\(2 \times 56 \times 3 = 336\) exact mathematical tie instances where integer inner products equal \(8p - 2\lceil d_1/2\rceil\) identically for truth and competitor). Table 2 reports the decisive outcome reproduced by `code/verify_legendre_shells.py`.

| Correlation Scorer Implementation | Arithmetic Domain | Exact Cross-Type Ties Preserved (`p = 11, 19, 31`) | Max Spurious Margin on Exact Midpoints | Linkage to Analytic Tie Constant |
|---|---|---:|---:|---|
| Exact Hamming distance counter | Exact integer \(\mathbb{Z}\) | **`336 / 336` (`100.0%`)** | `0` | **SOUND** (\(\frac{1}{2(1-q)}\) valid) |
| Direct bipolar dot-product accumulator | Exact integer / exact float integers | **`336 / 336` (`100.0%`)** | `0.0` | **SOUND** (\(\frac{1}{2(1-q)}\) valid) |
| **Normalized Rader `float64` FFT scorer** | IEEE-754 binary64 (\(\div 8p\) normalized) | **`117 / 336` (`34.82%`)** | **`3.330669e-16`** | **FAILED** (`219/336` ties broken by ULP roundoff) |
| **Unnormalized NumPy `float64` `ifft(fft)` (`code/verify_legendre_shells.py`)** | IEEE-754 binary64 complex DFT | **`329 / 336` (`97.92%`)** | **`2.842171e-14`** | **FAILED** (`7/336` ties broken at `p = 19, 31`) |

Because complex roots of unity \(e^{-2\pi i k / p}\) introduce shift-dependent \(1\text{--}2\;\mathrm{ULP}\) rounding residuals (\(\le 3.33 \times 10^{-16}\)) [7], [9], the `float64` FFT scorer breaks \(65.18\%\) of exact midpoint ties before the tie-break rule is ever reached! Binding analytic discrete-tie constants to an FFT decoder therefore requires **rounding real FFT correlation outputs to the nearest integer** (\(\mathrm{round}(\mathrm{Re}\,\hat{r}_s) \in \mathbb{Z}\), valid whenever total accumulated FFT error \(< 0.5\)) prior to tie resolution.

---

## 5. Scope Boundaries and Prior-Art Positioning

The concatenated Legendre-inner / Reed–Muller-outer codebook geometry connects directly to classic binary sequence and cyclic super-family constructions [1], [2], [3], [5], [6]. We claim neither general coding-theory optimality nor end-to-end retrieval latency superiority from this proof: its contribution is closing the exact two-shell event-union asymptotic for this frozen \(32p\) bank while proving why unrounded floating-point FFT scorers violate discrete tie corollaries.

---

## References

[1] A. M. Legendre, *Essai sur la théorie des nombres*. Paris: Duprat, 1798.

[2] S. W. Golomb, *Shift Register Sequences*. San Francisco, CA: Holden-Day, 1967.

[3] F. J. MacWilliams and N. J. A. Sloane, *The Theory of Error-Correcting Codes*. Amsterdam: North-Holland, 1977.

[4] C. M. Rader, "Discrete Fourier transforms when the number of data samples is prime," *Proc. IEEE*, vol. 56, no. 6, pp. 1107–1108, 1968.

[5] D. V. Sarwate and M. B. Pursley, "Cross-correlation properties of pseudorandom and related sequences," *Proc. IEEE*, vol. 68, no. 5, pp. 593–619, 1980.

[6] T. Helleseth and P. V. Kumar, "Sequences with low correlation," in *Handbook of Coding Theory*, V. S. Pless and W. C. Huffman, Eds. Elsevier, 1998, pp. 1765–1853.

[7] N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed. SIAM, 2002.

[8] R. G. Gallager, *Information Theory and Reliable Communication*. New York: Wiley, 1968.

[9] D. Goldberg, "What every computer scientist should know about floating-point arithmetic," *ACM Comput. Surv.*, vol. 23, no. 1, pp. 5–48, 1991.

[10] W. Feller, *An Introduction to Probability Theory and Its Applications*, vol. 1, 3rd ed. Wiley, 1968.
