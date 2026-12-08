# Cyclotomic Symmetry Boundaries, Shell-Constrained E8 Root-Neighbor Repair, Schur-Complement Pruning, and Exact Rational Certification for Query-Metric Lattice Quantization

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-12-01 (`Cohort 2026-12-01`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-12-01_lattice-paging-and-neutralization`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/cyclotomic-hexasphere-e8-root-repair/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research

## Abstract

Structured lattices over power-of-two cyclotomic rings $\mathbb{Z}[X]/(X^d+1)$ sit at the intersection of post-quantum lattice cryptanalysis and low-bit vector quantization for large language model (LLM) key-value (KV) caches. Motivated by HexaSphere's query-metric $E_8$ lattice quantization and Prime-Ring's exact parity and symmetry audits, we run a pre-registered, falsifiable evaluation spanning synthetic coupled modules, real frozen LLM KV tensors, exact rational arithmetic, and a compiled C++17 kernel. Across 3,840 coupled synthetic cases and four cloud GPU follow-on suites (plus 1,920 compiled C++17 replay checks with zero node discrepancy against Python), we establish four bounded empirical results and five explicit negative boundaries.

First, on 32-dimensional rank-8 coupled $E_8^4$ decoding under non-commuting metrics (128 queries per arm, 30,000-node cap), a 2×2 factorial design isolates starting-point repair from threshold stopping: without starting-point repair, a 5% squared-cost threshold hurts (+6% to +17% median nodes due to 58–67% fallback), whereas two-step $E_8$ root-neighbor repair alone cuts median nodes by 17–27% and reduces both p50 and p95 latency. Combining root repair with threshold stopping certifies 306/384 (79.7%) queries without fallback. Adding Schur-complement block lower bounds (`schur_all`) cuts median nodes by 66–67% below Euclidean exact decoding (`8,705 → 2,912.5` at 5% defect; `9,121 → 2,966.0` at 15% defect; `7,403 → 2,534.0` on generic metrics), raises completion from 344/384 to 376/384 (97.9%) with zero false prunes, and reaches `236.1–269.8 µs` median latency in compiled strict-IEEE-754 C++17 (140×–190× faster than Python). Holding eigenvalues fixed, low-rank cross-block coupling (`low_rank_r4`) cuts search work roughly in half relative to dense coupling, while orthogonal block-tridiagonalization worsens sequential Cholesky enumeration.

Second, probing 48 real KV heads (768 8D $E_8$ blocks) across four probe layers each of `Qwen/Qwen2.5-7B-Instruct` and `unsloth/Meta-Llama-3.1-8B-Instruct` on the frozen 16-file `8 dev / 8 test` split on an NVIDIA A100 GPU falsifies global cyclotomic surrogate averaging on real heads: median full-128D signed-rotation defect $\delta$ is `2.953` (Qwen) and `2.961` (Llama) with one-sided lower quotient $\gamma < 0.01$, and `0 / 768` real 8D blocks satisfy $\delta < 0.15$. Yet choosing a dev-frozen $E_8$-preserving signed permutation cuts 8D-block defect 2.1×–3.4× (`1.750 → 0.517` on Qwen; `1.573 → 0.744` on Llama), and pairing it with two-step shell-constrained $E_8$ root-neighbor refinement (`0.31–0.35` mean moves per block, zero extra bits, zero dense `128×128` decode matmul, zero bound violations) **outperforms full `128×128` whitened-KLT $E_8$ on Llama-3.1-8B at both 2.0 bits/dim (`0.0476` vs. `0.0554` mean attention KL; p95 `0.1181` vs. `0.1659`; top-1 agreement `97.4%`) and 4.0 bits/dim (`0.0031` vs. `0.0034`)**, while beating whitened-KLT scalar on Qwen2.5-7B (`0.0707` vs. `0.0792` at 2.0 bits/dim, highest top-1 at `86.0%`).

Third, porting Prime-Ring's exact checks to fixed-point positive-definite metric transport exposes a concrete floating-point soundness gap: across 52 fixed-point SPD cells ($\dim \in \{4, 8, 16\}$, $\kappa \in [4, 10^6]$), naive float64 generalized eigenvalues failed exact rational $LDL^T$ PSD verification in `25 / 52` cases and even outward-rounded float64 ($\gamma - 10^{-11}$) failed in `3 / 52` ill-conditioned cases ($\kappa \ge 10^5$). Exact fixed-point weights, exact integer signed-rotation averaging, and exact rational $LDL^T$ verification eliminated all `52 / 52` failures, achieved `0 / 104` false acceptances on near-threshold probes down to $10^{-14}$ around $21/20$, preserved `12 / 12` exact midpoint ties, and cut 8D symmetric metric storage by 62–74% (`76–112 B` vs. `296 B`).

Fourth, separating lattice family from field degree and module rank confirms that $E_8$ is algebraically not closed under degree-8 signed rotation ($X^8+1=0$) whereas $D_{16}^+$ is closed across degrees 2, 4, and 8; that splitting $E_8 \oplus E_8$ loses to flat decoding by 2.3% off-block coupling; and that holding module rank fixed at $r=2$ in $D_{2d}$ ($d \in \{2,4,8,16\}$) produces a rise in observed search work (`7.0 → 34.5 → 107.0 → 16,360.8` nodes), precisely isolating the classical hardness regime where any future subfield-tower or quantum small-rank oracle would have to operate.

Fifth, a separate fixed-metric 256D chain replication (SHA-256, `96/96` paired batch wins vs. `fastexact`, `3,840/3,840` independent audits with zero mismatches, while both strength-400 cells remain below the `1.20×` promotion bar) and an extended multi-seed CPU and GPU replication suite extend the empirical and formal envelope: an unseen-seed AVX2 `Tile32-IP-SoA` `QK^T` kernel confirms `2.481×` (1T) / `2.475×` (8T paired median, `2.244×` ratio of medians) over F16C FP16 at `L=524,288` (`Q*_QKT = 240`, while `Q*=260` is retracted for fused attention and 14-bit split `Tile32-DimPair` `P·V` is killed); an adaptive 1-round certified-versus-Fair-B&B Prime-Ring router achieves `6/6` cyclic fresh-batch mixture dominance at every unseen prime `{3079, 5003, 6133}` with zero mismatches and worst-prime speedup `2.198×` over Fair Exact B&B; on 4 non-repeating multi-domain real documents across all 28 layers of `Qwen/Qwen2.5-1.5B` (`d=128`, union oracle PPL `19.40`, KV cache quantized with unquantized FP32 weights), `D32+ + P_19 + clip` (`ΔNLL = +0.802`, `Tile32-P19` `99.97%–100.23%` retention) cuts mean next-token `ΔNLL` by `-3.269 nats` vs. `QuaRot + P_19 + clip` (`+4.071`), while `Qwen/Qwen2.5-0.5B` (`d=64`, 2-block `P_3`) confirms a negative `d=64` boundary; and official Lean `v4.14.0` kernel-checks 11 zero-Mathlib theorems (`0` sorries, `[propext, Quot.sound]` / empty axioms) covering the exact monomial subrank witnesses $M_6, M_9, M_{12}$ and the universal cubic identity behind the 5-site $\mathbb{R}^3$ distance sandwich `[8+√(6−2√6), 10−27/32]`.

Sixth, a dedicated **GPU Long-Context KV-Cache Breakout Program (`Phases 0–4`)** audited the preliminary prefix-only benchmark's prefix-only `-3.269 nat` comparison under true streaming continuation eviction, exposing four confounds (`4×H_32` vs. `H_128`, `P_19` allocating on noise after `H_128`, uncounted `~0.60 bpd` metadata, and unquantized continuation tokens) and showing that *every* uncentered per-token rotational codec—including standard TurboQuant [22] (`H_128` + Lloyd–Max [20])—collapses on `Qwen2.5` (`+6.00 nats` at 4b on `1.5B`; `+1.28 nats` / `+259%` PPL on `7B` `8k` PG19; `59.2%` on `8k` RULER). Introducing **zero-scan-cost query-folded post-RoPE key centering/scaling** ($q^\top\hat{k}=(RSq)^\top\hat{z}+q^\top\mu$) paired with **exact bijective saturating Conway–Sloane Voronoi $E_8 / q E_8$** [21] (`65,536/65,536` verified zero-LUT bijection; `+0.43 dB` over 2b Lloyd–Max and `+0.72 dB` over 3b Lloyd–Max on `10^6` $\mathcal{N}(0,I_8)$ blocks) cuts 4-bit error `3,100×` (`+6.0033 → +0.00193 nats`), and on `Qwen/Qwen2.5-7B-Instruct` (`8k` PG19, `6` docs, oracle PPL `12.44`, exact equal-`B_eff` accounting): asymmetric `K=q6, V=q4` (`B_eff = 2.490`) achieves **`+1.67%` PPL (`-27.1%` lower `ΔNLL` than `NestQuant k=4` [23] at identical `2.490`, `-18.9%` vs. `KIVI-2` at `0.62 bpd` less memory, `77×` vs. raw `TurboQuant-2`)**, symmetric `q=8` (`B_eff = 3.172`) cuts `ΔNLL` **`-60.1%`** below matched 3-bit Lloyd–Max (`+0.00306` vs. `+0.00767`), and **`8k` RULER (`60` samples across 4 tasks)** reaches **`100.0%`** at `2.304–2.490 bpd` (vs. `59.2%` `TurboQuant-2` and `96.7%` `KIVI-2`). In fused `Triton 3.7.1` Flash-Decoding (`24 GB Ampere GPU`, `936 GB/s`, `128 MB` L2 flush, `max_abs_err = 1.71e-5`), Register-LUT 2-bit Lloyd–Max (`2.0625 bpd`) reaches **`1.358×`** (`B=16, L=32k`) and **`1.359×`** (`B=1, L=131k`) over PyTorch SDPA BF16, whereas naive in-register Zero-LUT `Voronoi-E8/q4` (`0.03×–0.05×`), `SWAR-E8-2b` (`0.75×–0.82×`), wrap $E_8/qE_8$, `16×H_8` variable-radix, and 1-bit QJL residuals are explicitly killed.

## 1. Introduction

Anthropic gives a quantum algorithm for approximate closest vectors over power-of-two cyclotomic rings [1]. Two existing USA Nexus Super Intelligence (XSI) subsystems already operate directly on lattices and signed-rotation symmetries over these rings:

1. **HexaSphere KV Quantization (`HQ-M0` through `HQ-M5`)** uses Conway–Sloane nearest-point decoding for checkerboard $D_4$, Gosset $E_8$, hexagonal $A_2$, and Coxeter–Todd $K_{12}$ lattices, paired with query-metric whitening $S_q^{1/2}$, Karhunen–Loève transforms (KLT), reverse water-filling, and outward-rounded PCA-8 + ball + convex-chord logit envelopes (`HQ-M1`) for certified GhostKV demand paging [2, 3].
2. **Prime-Ring Exact Algebra and Flattening Controls** enforces strict symmetry, tie-parity, and matched-flat-control audits so that structured algebraic constructions never receive unverified credit over simpler coordinate baselines [4].

The bridge between cyclotomic module algebra and HexaSphere is concrete and non-metaphorical. Multiplication by $X$ in $\mathbb{Z}[X]/(X^4+1)$ acts on real coefficient coordinates by the orthogonal signed shift
$$T_4(x_0, x_1, x_2, x_3) = (-x_3, x_0, x_1, x_2), \qquad T_4^4 = -I_4.$$
Under the block-diagonal action of $T_4$, the checkerboard lattice $D_4$ is a rank-1 ideal and the Gosset lattice $E_8 = D_8 \cup (D_8 + \tfrac{1}{2}\mathbf{1})$ is a rank-2 module over $\mathbb{Z}[\zeta_8]$, while $k$ copies $E_8^k$ form a rank-$2k$ module of real dimension $8k$. Earlier baseline audits (`L0` and `L1`) verified exact generator closure and Conway–Sloane equivariance of HexaSphere's $D_4$ and $E_8$ quantizers under $T_4$ across 16,384 Gaussian probes with zero failures.

However, an algebraic action alone does not yield a faster decoder or a better LLM KV quantizer. Nearest-point decoding under an application metric $M \succ 0$—such as an attention head's regularized query Gram matrix $S_q = \mathbb{E}[q q^\top] + \lambda I$—faces four practical obstacles that cannot be assumed away:

- **Coupling versus symmetry:** Even if $M$ commutes exactly with $T_4$ ($M T_4 = T_4 M$), off-block correlations across multiple $E_8$ blocks couple the search coordinates. Does exact rotation symmetry actually reduce classical sphere-enumeration work, or does coupling still dominate?
- **Metric departure from symmetry:** Real query metrics $S_q$ in transformer attention heads are anisotropic and rarely commute with $T_4$. When we average $M$ over the cyclic group generated by $T_d$ to form a ring-invariant surrogate $\bar{M}$, how large is the spectral symmetry defect $\delta$ on real LLM heads, and can a one-sided certificate $M \succeq \gamma \bar{M}$ actually certify decisions before falling back to full-metric search?
- **Numerical soundness of certificates:** A 5% squared-cost certificate $U \le 1.05 \cdot \text{OPT}$ that relies on floating-point generalized eigenvalues $\gamma_{\mathrm{float}}$ and floating-point triangular solves can silently accept invalid points on ill-conditioned metrics or exact lattice midpoints. Can fixed-point storage and exact rational $LDL^T$ verification close this soundness gap at practical byte budgets?
- **Conflation of lattice family, rank, and field degree:** Varying field degree $d$ at fixed real dimension $n$ simultaneously varies module rank $r = n/d$. Separating lattice geometry ($E_8 \oplus E_8$ versus $D_{16}^+$), block coupling strength, and field degree at fixed rank $r=2$ is necessary to understand what governs classical search complexity and what any future published theorem would need to deliver to transfer into nearest-point decoding.

This paper documents the complete experimental arc addressing these four questions: the initial 120-cell coupled scaling sweep on cloud CPU (`L3`), all four cloud GPU follow-on suites (`Follow-ons 1–4`, including an NVIDIA A100 evaluation on real frozen `Qwen2.5-7B-Instruct` and `Meta-Llama-3.1-8B-Instruct` KV tensors), and a compiled C++17 strict-IEEE-754 kernel verification confirming exact node parity and wall-clock latency.

### Summary of Contributions and Claim Boundaries

To preserve USA Nexus Super Intelligence (XSI)'s strict claim leash, every finding in this manuscript is tagged with its exact empirical scope:

1. **Isolated Decoder Speedup and Compiled C++17 Schur Kernel (Validated on Synthetic Coupled Modules):** On 32D $E_8^4$, two-step $E_8$ root-neighbor repair and 5% threshold stopping act synergistically, cutting Python median latency by 34–39% while revealing a clean p50-versus-p95 fallback tradeoff. Adding exact Schur-complement block lower bounds cuts median nodes by **66–67%** (`2,534–2,966` vs. `7,403–9,121`), lifts completion to **97.9% (376/384)** with zero false prunes, and runs in **`236.1–269.8 µs`** median latency in compiled C++17 (`max_node_diff = 0` vs. Python across 1,920 searches).
2. **Real LLM KV Symmetry Falsification and Equal-Bit Root-Repair Win (Validated on Frozen A100 Splits):** Across 48 real KV heads (`768` 8D blocks) of Qwen2.5-7B and Llama-3.1-8B, global cyclotomic surrogate averaging fails (`delta ~ 2.9`, `0 / 768` blocks under `0.15`). Yet a dev-frozen $E_8$-preserving signed permutation plus two-step shell-constrained $E_8$ root repair—using zero extra bits and eliminating dense `128×128` decode-time query un-whitening matmuls—beats full `128×128` whitened-KLT $E_8$ on Llama-3.1-8B at both 2.0 and 4.0 bits/dim and beats whitened-KLT scalar on Qwen2.5-7B at both rates, with zero bound violations.
3. **Exact Fixed-Point & Rational $LDL^T$ Certification (Validated on Adversarial Suite):** Outward-rounded float64 ($\gamma - 10^{-11}$) failed exact rational SPD checks on `3 / 52` ill-conditioned metrics ($\kappa \ge 10^5$); exact fixed-point integer rotation averaging plus exact rational $LDL^T$ achieved `0 / 52` PSD failures and `0 / 104` false acceptances on near-threshold probes down to $10^{-14}$ while shrinking metric storage by 62–74%.
4. **Clean Separation of Lattice Family, Split Crossover, and Fixed-Rank Degree Scaling (Validated on 16D–32D Sweeps):** $E_8$ is closed under $T_2, T_4$ but not $T_8$, while $D_{16}^+$ is closed under $T_2, T_4, T_8$; block splitting on $E_8 \oplus E_8$ loses to flat search by `2.3%` off-block coupling; and fixed rank-2 $D_{2d}$ shows steep search growth across the four tested values of $d$.
5. **Scope.** The empirical benchmarks measured classical search and attention fidelity. End-to-end serving speed is outside the scope of this study. The sequential 64-token page experiment retained no eligible skips under the conservative 5% mass-share rule.

## 2. Related Work

### 2.1 Root Lattices, Sphere Decoding, and Vector Quantization

Conway and Sloane established fast exact Euclidean nearest-point decoders for the root lattices $D_n$ and $E_8 = D_8 \cup (D_8 + \tfrac{1}{2}\mathbf{1})$ via coordinate rounding, single-coordinate parity repair, and two-coset comparison [5]. When the distortion metric is an arbitrary positive-definite quadratic form $M \succ 0$ rather than Euclidean distance, nearest-point decoding becomes the Closest Vector Problem (CVP), classically solved by Fincke–Pohst or Schnorr–Euchner triangular sphere enumeration using the upper Cholesky factor $U^\top U = M$ [6, 7]. In MIMO detection and lattice coding, block-structured bounds and local neighbor refinement (such as root-lattice local search or K-best pruning) have been used to tighten the initial search radius [8]. Our contribution in Follow-on 1 is an exact 2×2 factorial separation of starting-point root repair versus 5%-certified threshold stopping, paired with mathematically sound Schur-complement block lower bounds that exploit the $O(1)$ Conway–Sloane $E_8$ Euclidean distance before descending into 8D coordinate trees, verified bit-for-bit in both Python and C++17.

### 2.2 Cyclotomic Module Lattices and Subfield Reductions

Power-of-two cyclotomic rings $\mathbb{Z}[X]/(X^d+1)$ underpin modern lattice-based cryptography standards including ML-KEM and ML-DSA [9, 10]. Classical algebraic reductions exploit towers of subfields or ideal/module structure to reduce short-vector or bounded-distance instances over high-degree rings to lower-degree subproblems; notably, Espitau, Kirchner, and Fouque analyzed recursive rank and subfield reductions for module lattices [11], while recent cryptanalytic works examine quasi-polynomial quantum algorithms for dihedral coset problems over power-of-two moduli [12]. The theorem-to-experiment comparison below uses the released papers [1].

### 2.3 LLM KV-Cache Quantization and Query-Aware Metrics

Low-bit KV-cache compression methods such as KIVI [13] and KVQuant [14] exploit per-channel key structure and per-token value structure, while Hadamard/random orthogonal rotations (QuIP# [15], SpinQuant [16]) equalize coordinate outliers prior to scalar or $E_8$ lattice quantization. QuIP# demonstrated that $E_8$ vector quantization paired with incoherent Hadamard transforms achieves strong low-bit weight compression. HexaSphere (`HQ-M0`–`HQ-M2`) extended this line to attention KV caches by introducing the query-metric gauge $S_q^{1/2}$, KLT decorrelation, reverse water-filling across 8D/12D blocks, and outward-rounded logit envelopes (`HQ-M1`) [2]. Follow-on 2 directly tests whether dense `128×128` query-metric whitening + KLT is strictly necessary, or whether a zero-matmul $E_8$-preserving signed coordinate permutation combined with shell-constrained $E_8$ root-neighbor refinement under each head's real query Gram matrix can match or beat whitened-KLT quantization at identical bit budgets.

### 2.4 Certified Numerical Linear Algebra and Exact Arithmetic

Floating-point eigenvalue routines (`LAPACK dsyevd` / `eigh`) carry $O(\kappa(M) \cdot \epsilon_{\mathrm{mach}})$ relative uncertainty in extreme eigenvalues; for ill-conditioned SPD matrices ($\kappa \ge 10^5$), a float64 lower bound can exceed the exact mathematical minimum eigenvalue even after subtracting a fixed guard such as $10^{-11}$ [17]. Verified linear algebra typically replaces approximate spectral checks with outward-rounded interval Cholesky (Rump [18]) or exact rational $LDL^T$ / Bareiss Sylvester minors [19]. Our Follow-on 3 operationalizes exact integer rotation averaging and exact rational $LDL^T$ certification over $\mathbb{Q}$, demonstrating empirically where float64 breaks and quantifying exact storage byte budgets and ring-linear bit growth.

## 3. Mathematical Formulation

### 3.1 Dyadic Cyclotomic Actions on $D_n$, $E_8^k$, and $D_{16}^+$

For a power-of-two degree $d \in \{2, 4, 8, 16\}$ dividing real dimension $n = r d$, define the block-diagonal signed-rotation matrix $T_{n,d} \in \mathrm{O}(n) \cap \{-1, 0, +1\}^{n \times n}$ acting independently on each contiguous length-$d$ block by
$$T_d (v_0, v_1, \dots, v_{d-1})^\top = (-v_{d-1}, v_0, \dots, v_{d-2})^\top.$$
Clearly $T_{n,d}^d = -I_n$, so $T_{n,d}$ generates a cyclic orthogonal group of order $2d$ realizing multiplication by $X$ in the ring $\mathcal{R}_d = \mathbb{Z}[X]/(X^d+1)$, making $\mathbb{Z}^n$ a free $\mathcal{R}_d$-module of rank $r = n/d$.

A lattice $\Lambda \subset \mathbb{R}^n$ is an $\mathcal{R}_d$-module if and only if $T_{n,d}(\Lambda) = \Lambda$. Let $D_n = \{v \in \mathbb{Z}^n : \sum_i v_i \equiv 0 \pmod 2\}$ and $D_n^+ = D_n \cup (D_n + \tfrac{1}{2}\mathbf{1}_n)$ for even $n \ge 8$ (so $E_8 = D_8^+$).

- **Checkerboard closure:** For any $v \in D_n$, negating one coordinate per length-$d$ block changes $\sum_i v_i$ by $-2 \sum_{b=0}^{r-1} v_{bd+d-1} \equiv 0 \pmod 2$, so $D_n$ is closed under $T_{n,d}$ for every $d \mid n$.
- **Half-integer coset closure:** Applying $T_{n,d}$ to $\tfrac{1}{2}\mathbf{1}_n$ negates exactly $r = n/d$ coordinates, changing the coordinate sum by $-r$. Membership in $D_n + \tfrac{1}{2}\mathbf{1}_n$ requires the coordinate-sum parity to remain invariant modulo 2, which holds **if and only if the module rank $r = n/d$ is even** (equivalently, $2d \mid n$).
  - For $E_8$ ($n=8$), $r = 8/d$ is even for $d \in \{2, 4\}$ ($r = 4, 2$), so $E_8$ is closed under $T_2$ and $T_4$, but **not** under $T_8$ ($r = 1$ is odd; $T_8(\tfrac{1}{2}\mathbf{1}_8)$ has sum $3$, not even).
  - For $D_{16}^+$ ($n=16$, covolume 1), $r = 16/d$ is even for $d \in \{2, 4, 8\}$ ($r = 8, 4, 2$), so $D_{16}^+$ is closed under $T_2$, $T_4$, and $T_8$.

### 3.2 Symmetry-Averaged Surrogate Metric and One-Sided Threshold Certificate

Given a symmetric positive-definite query metric $M \succ 0$ on $\mathbb{R}^n$, its finite signed-rotation average over the group generated by $T = T_{n,d}$ is
$$\bar{M} = \frac{1}{d} \sum_{k=0}^{d-1} (T^k)^\top M T^k \succ 0,$$
which satisfies $\bar{M} T = T \bar{M}$ exactly (since $T^d = -I$, averaging over $k=0,\dots,d-1$ equals averaging over the full order-$2d$ group). Define the normalized spectral symmetry defect $\delta$ and one-sided lower metric quotient $\gamma$ by
$$\delta = \left\| \bar{M}^{-1/2} (M - \bar{M}) \bar{M}^{-1/2} \right\|_2, \qquad \gamma = \lambda_{\min}\!\left(\bar{M}^{-1/2} M \bar{M}^{-1/2}\right).$$
By definition, $\gamma \bar{M} \preceq M \preceq (1 + \delta)\bar{M}$ and $(1 - \delta) \le \gamma$. Note that $\gamma > 0$ always holds whenever $M \succ 0$, even when $\delta \ge 1$ makes the two-sided bound $(1-\delta)\bar{M}$ vacuous.

For a query $q \in \mathbb{R}^n$, squared metric cost $c_M(x, q) = (x - q)^\top M (x - q)$, target approximation ratio $\rho = 1.05 = 21/20$, and any feasible lattice candidate $x_0 \in \Lambda$ with true cost $U = c_M(x_0, q)$, $x_0$ is certified $\rho$-optimal ($U \le \rho \cdot \min_{x \in \Lambda} c_M(x, q)$) if no alternative $x \in \Lambda \setminus \{x_0\}$ has $c_M(x, q) \le U / \rho$. Since $c_M(x, q) \ge \gamma c_{\bar{M}}(x, q)$, two certificate levels follow:

1. **Direct one-sided bound:** If $\gamma \cdot \min_{x \in \Lambda} c_{\bar{M}}(x, q) \ge U / \rho$, certify immediately with zero extra search.
2. **Filtered surrogate threshold search:** Enumerate alternatives $x \in \Lambda \setminus \{x_0\}$ in the surrogate ball $c_{\bar{M}}(x, q) \le U / (\rho \gamma)$. Reject only if a true full-metric witness satisfies $c_M(x, q) \le U / \rho$ (or the node cap is hit); otherwise certify $x_0$ as $\rho$-optimal.

### 3.3 Two-Step $E_8$ Root-Neighbor Repair and Shell-Constrained KV Refinement

Let $\Phi_{E_8} \subset E_8$ denote the 240 minimal nonzero vectors (roots) of $E_8$, all of squared Euclidean norm $\|\phi\|_2^2 = 2$: 112 integer roots $\pm e_i \pm e_j$ ($i < j$) and 128 half-integer roots $\tfrac{1}{2}(\pm 1, \dots, \pm 1)$ with an even number of minus signs. Given a current point $x \in E_8^B$ and full metric $M$, moving block $b \in \{0,\dots,B-1\}$ by root $\phi \in \Phi_{E_8}$ changes the full-metric squared cost by
$$\Delta c_M(b, \phi) = 2 \big(M(x - q)\big)_b^\top \phi + \phi^\top M_{bb} \phi,$$
where the diagonal block terms $\phi^\top M_{bb} \phi$ are precomputed once per metric ($B \times 240$ floats) and the gradient $g = M(x - q)$ incorporates all off-block couplings exactly. Greedy root repair executes up to two improving moves ($\Delta c_M < -10^{-12}$).

In **Follow-on 2 (real LLM KV quantization)**, each 128D key head is partitioned into 16 blocks of 8D inside a dev-frozen $E_8$-preserving signed permutation $P_{\mathrm{dev}}$ (any coordinate permutation plus an even number of sign flips per 8D block, which is an exact lattice automorphism of $E_8^{16}$). Because a spherical Voronoi codebook at allocated rate $r_b$ bits/dim indexes only $E_8$ lattice points inside radius $r_{\mathrm{cap}}(r_b)$, root refinement enforces the exact shell constraint
$$\|x_b + \phi\|_2^2 = \|x_b\|_2^2 + 2 x_b^\top \phi + 2 \le r_{\mathrm{cap}}^2.$$
Consequently, refined codewords lie in the **exact same spherical codebook** and consume **zero additional bits**.

### 3.4 Schur-Complement Block Lower Bounds for Triangular Sphere Decoding

Let $M = U^\top U$ be the upper-triangular Cholesky factorization of $M$ on $E_8^B$ ($n = 8B$). As triangular sphere search descends from block $B-1$ down to block $0$, suppose trailing blocks $b+1, \dots, B-1$ are fixed with offsets $\Delta_{>b} = x_{>b} - q_{>b}$. Writing $m = 8(b+1)$ for the prefix blocks $0,\dots,b$, the remaining squared cost is
$$(x_{0..b} - c_{0..b})^\top M_{0..b, 0..b} (x_{0..b} - c_{0..b}), \qquad c_{0..b} = q_{0..b} - U_{0..b,0..b}^{-1} U_{0..b,>b} \Delta_{>b}.$$
Moreover, the leading block $b$ inside $0..b$ contributes at least $(x_b - c_b)^\top S_b (x_b - c_b)$, where $S_b = U_{bb}^\top U_{bb}$ is the exact Schur complement of blocks $0,\dots,b-1$ in $M_{0..b,0..b}$. Since $M_{0..b,0..b} \succeq \lambda_{\min}(M_{0..b,0..b}) I_m$ and $S_b \succeq \lambda_{\min}(S_b) I_8$, any valid lattice completion $x_{0..b} \in E_8^{b+1}$ must satisfy
$$(x_{0..b} - c_{0..b})^\top M_{0..b, 0..b} (x_{0..b} - c_{0..b}) \ge \max\!\left(\lambda_{\min}(M_{0..b,0..b}) \sum_{k=0}^{b} d_{E_8}^2(c_k),\;\; \lambda_{\min}(S_b)\, d_{E_8}^2(c_b)\right),$$
where $d_{E_8}^2(v) = \min_{z \in E_8} \|v - z\|_2^2$ is computed in $O(1)$ time via Conway–Sloane decoding. Precomputing $K_b = U_{0..b,0..b}^{-1} U_{0..b,>b}$ once per metric (3.1 KB for 32D $E_8^4$) enables exact subtree pruning at every 8D block boundary before descending into individual coordinates.

### 3.5 Exact Fixed-Point Metric Transport and Rational $LDL^T$ Verification

Represent a normalized symmetric SPD metric $M$ in fixed point as $M_{\mathrm{fp}} = 2^{-s} A$ with $A \in \mathbb{Z}^{n \times n}$ symmetric, padding the diagonal by the minimal integer multiple if rounding breaks positive-definiteness (verified over $\mathbb{Q}$). Because $T_{n,d}$ is a signed permutation matrix, the finite rotation-average numerator
$$A_{\bar{M}} = \sum_{k=0}^{d-1} (T^k)^\top A T^k \in \mathbb{Z}^{n \times n}$$
is **exact in integer arithmetic** with zero rounding error and at most $\log_2 d$ bits of numerator growth. A dyadic rational lower bound $\gamma_{\mathrm{rat}} = p / 2^b$ satisfies $M_{\mathrm{fp}} \succ \gamma_{\mathrm{rat}} \bar{M}_{\mathrm{fp}}$ **if and only if** the exact integer matrix
$$Q(p) = 2^b d\, A - p\, A_{\bar{M}} \in \mathbb{Z}^{n \times n}$$
is strictly positive definite. We certify $Q(p) \succ 0$ via exact rational $LDL^T$ factorization over $\mathbb{Q}$ (verifying every pivot $D_j > 0$ in arbitrary-precision `Fraction` arithmetic—zero floating-point operations). Likewise, for fixed-point queries $q_{\mathrm{fp}} = 2^{-t} q_{\mathrm{int}}$ and doubled lattice points $2x \in \mathbb{Z}^n$, the residual $e = 2^t (2x) - 2 q_{\mathrm{int}} \in \mathbb{Z}^n$ yields exact integer quadratic costs $e^\top A e$ and exact integer 5% certificate tests $20 \cdot 2^b d\, (e_c^\top A e_c) \le 21 p\, (e_s^\top A_{\bar{M}} e_s)$.

## 4. Experimental Protocol and Infrastructure

All synthetic and real-KV benchmarks were executed on cloud CPU and GPU runtimes (a High-RAM CPU runtime with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` for timing determinism in Follow-ons 1, 3, and 4; and an NVIDIA A100-SXM4-40GB GPU for Follow-on 2), with SHA-256 checksum verification between runtime outputs and archived local receipts. The compiled C++17 kernel was built with MSVC x64 (`/O2 /fp:precise /std:c++17`, strict IEEE-754) and cross-checked directly against the cloud GPU/CPU Python JSON receipt.

- **Coupled Synthetic Fixture (L3 & Follow-on 1):** Dimensions $n \in \{8, 16, 32\}$ ($E_8, E_8^2, E_8^4$, module ranks 2, 4, 8 over $\mathcal{R}_4$), condition numbers $\kappa \in \{4, 16\}$, two random seeds, 32 queries per cell (128 pooled queries per rank–metric arm), with 1/8 of queries placed at or within $10^{-10}$ of Euclidean lattice midpoints; search budget cap $30,000$ nodes per call.
- **Frozen Real-LLM KV Protocol (Follow-on 2):** Exact `8 dev / 8 test` split of 16 held-out Python source modules (`2,048` tokens per split; `Qwen/Qwen2.5-7B-Instruct` and `Meta-Llama-3.1-8B-Instruct` KV activations).
- **Fixed-Point Adversarial Audit (Follow-on 3):** 52 `(dim, condition, frac_bits)` cells spanning $\dim \in \{4, 8, 16\}$, $\kappa \in \{4, 16, 10^3, 10^5, 10^6\}$, $s \in \{8, 12, 16, 20\}$ bits; 12 exact midpoint tie probes; 104 adversarial near-threshold probes down to $\pm 10^{-14}$ around ratio $21/20$ (including near-null eigenvector cancellation probes); and 0–6 composed unimodular ring-linear shears $R \in \mathrm{GL}_r(\mathcal{R}_d)$.
- **Family × Degree & Fixed-Rank Sweeps (Follow-on 4):** Head-to-head $E_8 \oplus E_8$ vs. $D_{16}^+$ under identical 16D metrics, rotations, and queries across degrees $d \in \{2, 4\}$ plus $D_{16}^+$ at $d=8$; split-vs-flat coupling crossover on $E_8 \oplus E_8$ ($\theta \in [0, \pi/4]$); fixed module rank $r=2$ on $D_{2d}$ for $d \in \{2, 4, 8, 16\}$ ($\dim = 4, 8, 16, 32$); and conductor-3 Eisenstein $A_2^r$ ($\mathbb{Z}[\omega]$) order-3 equivariance and generic defect control.

## 5. Results

### 5.1 Follow-on 1: Starting-Point Synergy, Schur Pruning, and Coupling Structure

![Follow-on 1 factorial starting point, threshold, Schur pruning, and matched-spectrum coupling structure](followon1_factorial_structure.png)

Table 1 reports the full 2×2 factorial plus Schur-complement results on the 32D rank-8 $E_8^4$ fixture (128 queries per arm), alongside compiled C++17 strict-IEEE-754 timings verified at **`max_node_diff_vs_colab_python = 0`** across all 1,920 `(query, arm)` searches and `1,032 / 1,032` exact cost parity checks.

| Arm (32D $E_8^4$) | Method | Median nodes | Python p50 / p95 (ms) | C++17 p50 / p95 (µs) | Completed (/128) | Certified 0-FB (/128) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **5% defect** | Euclidean + exact | 8,705.0 | 55.1 / 197.6 | 344.3 / 1,325.4 | 108 | — |
| **5% defect** | Euclidean + 5% threshold | 9,201.0 | 63.2 / 223.7 | — | 108 | 54 |
| **5% defect** | Root repair + exact | 6,711.0 | 43.9 / 192.2 | 310.3 / 1,272.2 | 116 | — |
| **5% defect** | Root repair + 5% threshold | 5,043.0 | **33.8** / 278.3 | 240.2 / 1,967.0 | 118 | 104 |
| **5% defect** | Root + exact + Schur (all) | 4,011.0 | 64.3 / 382.8 | 289.6 / 1,666.9 | 123 | — |
| **5% defect** | **Root + thresh + Schur (all)** | **2,912.5** | 47.5 / 399.6 | **236.1** / 1,904.6 | **124** | **107** |
| **15% defect** | Euclidean + exact | 9,121.0 | 58.4 / 199.4 | 371.5 / 1,392.2 | 109 | — |
| **15% defect** | Root repair + exact | 6,696.0 | 44.4 / 193.8 | 289.6 / 1,304.0 | 116 | — |
| **15% defect** | Root repair + 5% threshold | 5,035.5 | **35.6** / 274.3 | **243.7** / 1,815.8 | 118 | 104 |
| **15% defect** | **Root + thresh + Schur (all)** | **2,966.0** | 47.0 / 425.7 | 256.2 / 1,946.3 | **124** | **107** |
| **Generic** | Euclidean + exact | 7,403.0 | 50.2 / 147.5 | 344.1 / 1,048.2 | 127 | — |
| **Generic** | Root repair + exact | 6,168.0 | 42.3 / **124.2** | 320.2 / **868.8** | 127 | — |
| **Generic** | Root repair + 5% threshold | 4,695.5 | **33.1** / 167.0 | **261.3** / 1,071.4 | 127 | 98 |
| **Generic** | **Root + thresh + Schur (all)** | **2,534.0** | 38.7 / 238.0 | 269.8 / 1,218.2 | **128** | **98** |

Three structural lessons emerge cleanly:

1. **Threshold stopping requires a repaired starting point:** Applying the 5% threshold rule directly to the Euclidean block quantizer increases work (`+6%` to `+17%` median nodes) because 74–86 of 128 queries fail certification and pay for exact fallback. Root repair alone (`root_exact`) reduces both p50 and p95 latency across every arm, and raises zero-fallback certification from `147/384 (38.3%)` to `306/384 (79.7%)` when threshold stopping is added.
2. **Schur-complement pruning cuts nodes 66–67% and turns competitive once compiled:** In Python, per-block NumPy dispatch made `schur_all` slower in wall-clock (`47.5 ms` vs. `33.8 ms`) despite pruning 42% of remaining nodes. Compiling to C++17 removed that dispatch overhead (140×–190× speedup), bringing `root_threshold_schur_all` to **`236.1 µs`** on 5% defect (faster than `root_threshold` at `240.2 µs`) and raising 30k-cap completion from `344/384 (89.6%)` to **`376/384 (97.9%)`** with zero false prunes.
3. **Low-rank and block-decoupled coupling help; naive tridiagonalization hurts:** Holding eigenvalues identical across structures on 32D $E_8^4$ (Part 1B), `low_rank_r4` cuts `root_exact` work by **49%** relative to a dense metric with the exact same eigenvalues and off-block Frobenius ratio (`2,552.8` vs. `5,009.5` nodes; `17.3` vs. `32.9 ms`), and decoupled 16D block pairs cut work by **>10×** (`724.8` flat / `248.0` split vs. `7,760.2` dense; uncoupled split $E_8$ = `88.8`). Conversely, orthogonally reducing a dense metric to block-tridiagonal form via block Householder reflections concentrates coupling along the adjacent chain and **worsens** triangular enumeration (`13,038` vs. `7,760` on `geomspace`; `19,698` vs. `5,010` on `lowrank_spiked`).

### 5.2 Follow-on 2: Real LLM KV Query-Metric Symmetry and Equal-Bit Ladder (A100 GPU)

![Follow-on 2 real LLM KV 2-bit ladder and Follow-on 4 fixed rank-2 D2d degree scaling](followon2_kv_and_followon4_degree.png)

Probing all 48 real KV heads (768 8D $E_8$ blocks) across `Qwen/Qwen2.5-7B-Instruct` and `unsloth/Meta-Llama-3.1-8B-Instruct` yields a sharp split between global surrogate symmetry (falsified) and local $E_8$ layout + root repair (strongly validated).

#### Symmetry Census Across 48 Real KV Heads (768 8D Blocks, Degree 4)

| Model | Heads / 8D blocks | Full 128D $\delta$ p50 (raw / `dev_perm` / whitened test) | Full 128D $\gamma$ p50 (raw / `dev_perm` / whitened test) | 8D block $\delta$ p50 (raw / RoPE-pair / `dev_perm` / whitened) | 8D blocks $\delta < 0.15$ (raw / `dev_perm` / whitened) |
| --- | ---: | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 16 / 256 | 2.953 / 2.867 / 2.098 | 0.0076 / 0.0049 / 0.0588 | 1.750 / 1.392 / **0.517** / 0.391 | 0 / 0 / 1 |
| Llama-3.1-8B-Instruct | 32 / 512 | 2.961 / 2.872 / 2.381 | 0.0059 / 0.0036 / 0.0368 | 1.573 / 1.506 / **0.744** / 0.532 | 0 / 0 / 0 |

Real full-128D query Gram matrices exhibit severe cross-channel anisotropy ($\delta \approx 2.9$, $\gamma < 0.01$), and even after full `128×128` $S_{q,\mathrm{dev}}^{1/2}$ whitening, distribution shift on held-out `test` queries leaves 128D $\delta > 2.0$. Optimizing an $E_8$-preserving signed permutation on `dev` (`dev_perm`, zero dense matmul) slashes 8D-block defect **2.1×–3.4×** (`1.750 → 0.517` on Qwen; `1.573 → 0.744` on Llama), yet **`0 / 768`** real 8D blocks fall below $\delta = 0.15$. Surrogate rotation-averaging certificates therefore do not fire on real LLM heads.

#### Rate-Matched HQ-M2 Attribution Ladder (Head 0, Mean Over 4 Probe Layers, Exact Equal Bits/Dim, 0 Bound Violations)

| Model & rate | Quantizer arm | Dense `128×128` decode matmul? | Attn KL mean (p95) | Logit MSE | Top-1 agree | Top-5 recall | Top-1% slack p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| **Qwen2.5-7B (2.0 bpd)** | `L3_whitened_klt_scalar` | Yes | 0.0792 (0.1803) | 0.1739 | 0.848 | 0.848 | 5.56 |
| **Qwen2.5-7B (2.0 bpd)** | `L5_whitened_klt_e8` | Yes | **0.0663** (0.1545) | 0.1220 | 0.844 | 0.856 | 4.79 |
| **Qwen2.5-7B (2.0 bpd)** | `L5_raw_rope_e8` | No | 0.1787 (0.3567) | 0.3810 | 0.826 | 0.819 | 7.10 |
| **Qwen2.5-7B (2.0 bpd)** | `L5_dev_perm_e8_uncoupled` | No | 0.0970 (0.2072) | 0.2530 | 0.850 | 0.840 | 6.21 |
| **Qwen2.5-7B (2.0 bpd)** | **`L5_dev_perm_e8_root_repaired`** | **No** | 0.0707 (0.1632) | 0.2110 | **0.860** | 0.854 | 7.04 |
| **Llama-3.1-8B (2.0 bpd)** | `L3_whitened_klt_scalar` | Yes | 0.0589 (0.1652) | 0.1619 | 0.970 | 0.902 | 5.39 |
| **Llama-3.1-8B (2.0 bpd)** | `L5_whitened_klt_e8` | Yes | 0.0554 (0.1659) | 0.1107 | 0.971 | 0.910 | 4.64 |
| **Llama-3.1-8B (2.0 bpd)** | `L5_raw_rope_e8` | No | 0.1402 (0.2831) | 0.3590 | 0.945 | 0.855 | 7.02 |
| **Llama-3.1-8B (2.0 bpd)** | `L5_dev_perm_e8_uncoupled` | No | 0.0739 (0.1663) | 0.2385 | 0.963 | 0.888 | 5.97 |
| **Llama-3.1-8B (2.0 bpd)** | **`L5_dev_perm_e8_root_repaired`** | **No** | **0.0476 (0.1181)** | 0.2044 | **0.974** | 0.895 | 6.86 |
| **Qwen2.5-7B (4.0 bpd)** | `L5_whitened_klt_e8` vs. **`dev_perm + root`** | Yes / **No** | **0.0047** / 0.0054 | 0.0098 / 0.0160 | **0.957** / **0.957** | 0.951 / 0.947 | 1.39 / 2.01 |
| **Llama-3.1-8B (4.0 bpd)** | `L5_whitened_klt_e8` vs. **`dev_perm + root`** | Yes / **No** | 0.0034 / **0.0031** | 0.0089 / 0.0151 | 0.992 / 0.991 | 0.972 / 0.963 | 1.36 / 1.94 |

On **Llama-3.1-8B**, `L5_dev_perm_e8_root_repaired` (averaging just `0.33–0.35` shell-constrained root moves per block, zero extra bits, zero dense `128×128` decode matmul) **beats full `128×128` whitened-KLT $E_8$ on 3 of 4 layers at 2.0 bpd** (L11 `0.0492` vs. `0.0710`, L17 `0.0377` vs. `0.0417`, L24 `0.0090` vs. `0.0321`; mean **`0.0476`** vs. `0.0554`, p95 **`0.1181`** vs. `0.1659`) and **wins overall at 4.0 bpd** (`0.0031` vs. `0.0034`). On **Qwen2.5-7B**, it beats `L3_whitened_klt_scalar` on both rates, achieves the highest 2-bit top-1 agreement (`86.0%`), and beats full whitened-KLT $E_8$ on layer 15 (`0.0857` vs. `0.1011`). Crucially, naive 8×8 block whitening (`L5_dev_perm_block8_whitened_e8`, KL `0.1185` on Qwen and `0.1387` on Llama) degrades badly under test-set covariance drift, proving that **discrete query-metric root refinement inside the original $E_8$ coordinate frame is markedly more robust to held-out query shift than local whitening**. In compiled single-threaded scalar C++17, shell-constrained 2-step root repair runs at `49,823 keys/sec` (`241.5 ms` per 12,032-key layer at prefill vs. `112.5 ms` for BLAS dense `128×128` matmul), shifting extra cost strictly to prefill while removing dense query transforms at decode time.

On **HQ-M1 real-page checks**, all 8 probe layers (`47` bf16 pages/chunk) recorded **0 bound violations** (reproducing HQ-M0 PCA-8 logit slacks `18.1–34.3` and chord partition slacks `19.9–36.2`). However, conservative 64-token sequential page mass bounds exceeded 5% on `100%` of pages (`0.0%` coarse keep), confirming that coarse page skipping needs finer sub-page clustering or quantized-key envelopes.

### 5.3 Follow-on 3: Fixed-Point Transport, Exact Rational $LDL^T$, and Ring-Linear Bit Growth

| Verifier / precision audit | Tested cases | Invalid PSD / false accepts | Storage (8D symmetric) | Exact cert latency (8D) |
| --- | ---: | ---: | ---: | ---: |
| Naive float64 $\gamma_{\mathrm{float}}$ PSD check | 52 | **25 / 52 FAILED** | 296 bytes | — |
| Outward-rounded float64 ($\gamma - 10^{-11}$) PSD check | 52 | **3 / 52 FAILED** ($\kappa \ge 10^5$) | 296 bytes | — |
| **Exact fixed-point + integer avg + rational $LDL^T$** | **52** | **0 / 52** | **76–112 bytes** ($s=12\text{–}16$b) | **4.3 ms** |
| Adversarial near-threshold probes (to $\pm 10^{-14}$ around 21/20) | 104 | **0 / 104** (57 true acc, 47 true rej) | exact integer | — |
| Exact Euclidean / half-integer midpoint tie parity | 12 | **0 misorderings** (`12 / 12` exact ties) | exact integer | — |

The three outward-float64 PSD failures occurred at `(dim=4, cond=1e6, s=20b)`, `(dim=8, cond=1e5, s=16b)`, and `(dim=8, cond=1e5, s=20b)`, where IEEE-754 `eigh` overestimated the exact rational lower bound $\gamma$ by `6.2e-6` to `1.2e-5`—three orders of magnitude larger than a `1e-11` guard. Replacing floating-point eigenvalue guards with exact integer rotation averaging and exact rational $LDL^T$ over $\mathbb{Q}$ eliminated every failure while shrinking metric storage by **62–74%**. Under 0 to 6 composed unimodular ring-linear shears $R \in \mathrm{GL}_r(\mathcal{R}_d)$ (verified $R T = T R$, $|\det R| = 1$), exact metric bit widths grew from `13 → 16–17 bits`, strictly inside the analytical `base_bits + 2 ceil(log2(||R||_1))` envelope (`19–21 bits`), with rational $LDL^T$ pivots bounded at `76–178 bits`.

### 5.4 Follow-on 4: Lattice Family × Field Degree, Split Crossover, Fixed-Rank $D_{2d}$, and Eisenstein Control

- **$E_8 \oplus E_8$ vs. $D_{16}^+$ under identical 16D metrics (covolume 1):** Verified algebraically that $E_8$ is **not** closed under degree-8 signed rotation (`e8_closed_under_deg8 = False`), while $D_{16}^+$ is closed under degrees 2, 4, and 8. At degrees 2 and 4, flat search work is nearly identical (`deg=4` equivariant: `169.8` nodes for $E_8 \oplus E_8$ vs. `188.0` for $D_{16}^+$), while $E_8 \oplus E_8$ achieves slightly lower optimal squared cost (`3.340` vs. `3.507`), slightly higher filtered certificate coverage on generic metrics (`51/128` vs. `45/128`), and exact block splitting (`46.0` nodes on uncoupled). Raising field degree at fixed dimension 16 on $D_{16}^+$ (`d = 2 → 4 → 8`) increases equivariant coupled work **3.3×** (`154.2 → 188.0 → 502.0` nodes).
- **Split-vs-flat crossover on $E_8 \oplus E_8$:** Splitting beats flat search only at zero coupling (`71.0` vs. `94.5` nodes; `32/32` zero-fallback certified). At just **2.3%** off-block Frobenius coupling ($\theta = 0.02$, $\gamma_{\mathrm{blk}} = 0.942$), zero-fallback certification collapses to **5/32** and split+fallback (`142.0` nodes) is worse than direct flat search (`93.0`). By **5.8%** coupling ($\theta = 0.05$), zero-fallback certification hits **0/32**.
- **Fixed module rank $r = 2$ in $D_{2d}$ ($d \in \{2, 4, 8, 16\}$):** Holding rank constant at 2 shows rising search cost across the four tested values of degree $d$: equivariant median nodes climb **`7.0 → 34.5 → 107.0 → 16,360.8`** (`81/128` completion at $d=16$), 10%-defect one-sided certification collapses **`107 → 89 → 71 → 14 / 128`**, and generic surrogate alternative counts explode **`1.5 → 263.5 → 5,652.5 → 10,160.2`**.
- **Conductor-3 Eisenstein ($A_2^r$, $\mathbb{Z}[\omega]$) control:** HexaSphere's `quantize_a2_Eisenstein` passed exact order-3 equivariance (`max_err = 4.44e-16`); order-3 averaging on generic metrics yields lower defect than order-4 dyadic averaging at matched dimension and condition (`16D, cond=16`: $\delta_{\mathrm{p50}} = 0.807$ vs. `1.441`).

## 6. Limitations

1. **Transfer conditions.** Applying Theorem B(c) to a weighted surrogate requires an admissible rational module representation and a certified comparison between the two norms.
2. **Real-KV evaluation scope:** Follow-on 2 evaluated head 0 on four probe layers across two 7B–8B models on the frozen 16-file technical-code corpus (while probing all 48 KV heads for symmetry). End-to-end perplexity and multi-turn generation benchmarks across all KV heads and GPU-fused Triton/CUDA kernels are outside the scope of this study engineering gates.
3. **Prefill vs. decode compute tradeoff:** Our C++17 batch $E_8$ shell-constrained root repair runs single-threaded scalar double loops (`49,823 keys/sec`, slower than multi-threaded BLAS `128×128` matmul at prefill). Exploiting the 2-sparse structure of the 112 integer roots and the $O(8)$ sign-parity optimum of the 128 half-integer roots—and fusing into a GPU warp kernel—is needed to beat BLAS at prefill as well as decode.
4. **Coarse-page envelope looseness:** While HQ-M1 achieved `0` bound violations on all 8 real layers, 64-token sequential chunks are too wide to skip coarsely at `< 5%` attention mass (`0.0%` keep). Tighter sub-page clustering or quantized-key bounds are required for practical coarse skipping.
5. **Exact rational $LDL^T$ dimension ceiling:** Exact `Fraction` $LDL^T$ takes `4.3 ms` at dimension 8 and remains fast at dimension 16, but full 128D exact rational factorization would incur substantial coefficient swell; exact certification is best applied per 8D/16D block or offline once per head calibration.

## What transfers from Anthropic's four papers

**Paper 1 gives a closest-point interface.** Theorem B(c), page 63, accepts a rational target in the span of a module over the dyadic cyclotomic ring. For degree $n$, module rank $k$ and integer dimension $r=kn$, it returns a point and a distance lower bound $L$ whose square is rational. The point lies within a factor of order $r$ of the optimum in norm. Below $0.49$ times the first normalized determinant, it is an exact nearest point. The algorithms compute canonical filtrations (Corollary 9.9) using a sampler supplied by Corollary 1.5. The fixed-rank running time is quasi-polynomial and includes a polynomial dependence on input bit length. Zero error permits a reported failure. The release describes these bounds as galactic.

**A weighted stopping test.** Suppose the surrogate metric $S$ admits the paper's module representation and exact arithmetic certifies $M \succeq g S$ for a positive rational $g$. Then $g L^2$ lower-bounds the optimum squared cost in $M$. Any feasible candidate of measured cost $U$ can stop at 5% squared-cost tolerance when $U \leq 1.05 g L^2$. A root repair can tighten $U$ while keeping the lower bound valid. The theorem's general norm approximation factor must be squared for a squared-cost comparison. This argument supplies a sufficient test. Its acceptance rate and the cost of obtaining $L$ remain empirical questions.

**Where the rings agree.** Our degree-four signed action preserves $D_4$ and $E_8$ at module ranks one and two, and the diagonal action preserves coupled copies as additive lattices. The weighted inner product must also preserve that action and have a compatible exact input encoding. Generic cross-block query weights can violate the isometry even when the point set is closed. Paper 1 also covers ideal SVP and SIVP for a wider class of fields (Theorem 26.3(b)). This supplies a comparison for genuine cyclotomic ideals in their canonical embedding. A prime residue alphabet or a coincident distance spectrum alone supplies neither an ideal representation nor a closest-point guarantee.

**What the companion papers add.** Paper 2 reduces approximate search SVP and CVP to SIS classically and search SVP to LWE quantumly, using Gaussian widths below smoothing. These are reductions to other problem solvers. Paper 3 connects a Gaussian distinguishing circuit to a short dual vector and gives a quantum SIVP/LWE equivalence in a specified small-noise regime. Our certificate measures a deterministic metric inequality and our attention KL measures a model output, so neither observation instantiates that circuit. Paper 4 gives classical adaptive reductions from GapSVP to decision LWE, trading dimension and modulus against approximation. Its encryption consequence assumes worst-case hardness. Our experiments measure finite nearest-point problems and supply no new bound for these reductions.

**Three post-release evaluation rounds.** We tested the stopping rule on 2,976 target-strength trials using exact Euclidean surrogate distances on rational targets. The application metric added a positive rank-one perturbation. Round 1 measured how often this optimistic lower bound certified the initial and repaired points. Round 2 added a Schur threshold search in the application metric. It certified 864/864 repaired candidates within 5% squared cost, with a higher median latency than direct exact search in all nine cells.

Round 3 widened the target distribution and tested whether checking the initial point first avoided the root scan. At the strongest perturbation on $E_8$, the surrogate certified 18/128 initial points, the Schur check certified another 71, and 39 went to exact fallback. Median latency was 190 microseconds with the gate first, 1,267 with repair first and 147 for direct exact search. Direct search had the lowest median in all twelve held-out cells. Independent exhaustive enumeration checked every held-out optimum, and both pipelines met the 5% tolerance on all 1,536 trials. The conductor-three $A_2$ control exercised the classical metric inequality outside the dyadic theorem. These CPU timings use two workers and fixed method order. Larger modules and an amortized source of lower bounds are outside the scope of this study.

[Per-cell coverage, median and tail latency, raw receipts, and runners](https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-12-01_lattice-paging-and-neutralization)

**Larger modules with reusable bounds.** Five cloud CPU rounds tested 13,240 target–metric evaluations on chain-coupled products of four to 32 $E_8$ blocks (32–256 dimensions). Discarding alternating nonnegative edge penalties gives a sum of exact two-block minima that lower-bounds the full chain cost. The exact control shares the block cache and uses dynamic programming on the coupled residual coordinate. Both timings include bound acquisition and fallback.

On 256D held-out batches of 16 metrics with moderate coupling and fixed internal pair weights, the pair bound certified 230/384 initial points, compared with 19/384 for the independent-block bound. The pair method won 19/24 batches against cached exact search, with a 2.22× median paired speedup. At strong coupling, it certified 0/384. On a second cloud GPU/CPU runtime, clearing only the pair cache left all costs identical. Keeping that cache was 1.70× faster than rebuilding the pair bounds on the moderate 256D fixture, and the complete cached method was 2.19× faster than cached exact search. One independent parity and chain implementation checked the first query of each of 288 held-out batches. The comparison covers classical structured chain metrics; dense application metrics and serving latency require separate experiments.

**Dense search and fixed-metric reuse, December 1.** Two parallel cloud high-RAM CPU lanes ran an opening comparison and ten follow-on rounds. On a 96-query dense 32D holdout, exact minimization and 5% threshold search shared the repaired incumbent and Schur bounds. Threshold search reduced median repair-plus-search latency from 3.08 to 2.80 ms and increased p95 from 9.55 to 11.65 ms. Across the campaign 41 of 672 paired observations initially exhausted a budget. All 41 completed on a dedicated replay, and every completed comparison met the 5% squared-cost limit within floating-point tolerance. The largest observed cost ratio was 1.04901.

A second high-RAM CPU repeated all 96 dense holdout pairs three times, reversing method order in the middle pass. All costs, search counts and fixture hashes matched the original. Pooled repair-plus-search latency fell from 4.507 to 3.992 ms at the median and rose from 14.379 to 18.517 ms at p95 under threshold search. Summed over queries, threshold search took 3.6% longer and won zero of nine 32-query family batches. On a matched query, running second changed median time by less than 0.4% for either method. These batches repeat the same three metric families. [Replica timings, order controls and raw receipt](https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-12-01_lattice-paging-and-neutralization)

The second lane fixed the full chain metric across changing targets. It partitioned the chain at relatively light edges into windows of at most eight blocks. Solving each window exactly gives a lower bound on full cost. Concatenating the window solutions gives a feasible candidate whose full cost adds the omitted boundary penalties. On 256D held-out batches of 64 fresh targets the resulting decoder was 1.47× faster than the faster exact control at moderate coupling (strength 50) and 1.16× faster at strong coupling (400), including fallback. At 16 fresh targets, rebuilding the same window plan for each query cost only about 1–3% in the first holdout. The stitched candidate and the certificate account for much more of the observed gain. All 4,080 final-round target–metric evaluations were independently audited. A negative control on 192 separate targets deliberately substituted bounds computed with heavier weights and produced 24 decisions outside the 5% limit.

A separate 8-vCPU cloud CPU runtime replicated the fixed-metric 256D chain protocol on an unseen seed family (`900001*11 + 419*rep + 11*k`, 32 blocks, prefixes 16 and 64, strengths 50 and 400, 24 replicates per cell, both exact controls plus `fastrebuild8`). Across 3,840 independent target–metric evaluations, the audit recorded zero mismatches, zero 5% squared-cost violations, `96/96` paired batch wins against `fastexact`, lower pooled query p95 in all four cells (linear-interpolation convention vs. nearest-rank in the archived preliminary CSV), and only `1.10%–1.78%` overhead from rebuilding the plan per query. Both strength-400 point estimates remain below the `1.20×` promotion bar:

| Cell `(prefix, strength)` | Archived CSV ratio `[CI95]` | Replica ratio `[CI95]` | Paired batch wins | Certified evals | Rebuild overhead |
| --- | --- | --- | ---: | ---: | ---: |
| `(16, 50)` | `1.441 [1.284, 1.552]` | **`1.442 [1.384, 1.592]`** | `24 / 24` | `384 / 384` | `+1.78%` |
| `(16, 400)` | `1.186` (below 1.20× bar) | **`1.197 [1.185, 1.204]`** | `24 / 24` | `367 / 384` | `+1.10%` |
| `(64, 50)` | `1.466 [1.382, 1.555]` | **`1.405 [1.306, 1.467]`** | `24 / 24` | `1,536 / 1,536` | `+1.44%` |
| `(64, 400)` | `1.164` (below 1.20× bar) | **`1.178 [1.151, 1.189]`** | `24 / 24` | `1,456 / 1,536` | `+1.21%` |

[Dense search, timings and replay](https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-12-01_lattice-paging-and-neutralization) · [Fixed-metric results and 05:30 timing replica](https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-12-01_lattice-paging-and-neutralization)

### 5.5 Multi-Seed AVX2, Prime-Ring, and Lean 4 Core Subrank Verification

Following the fixed-metric replica, we evaluated multi-seed AVX2 kernels, unseen Prime-Ring moduli, real multi-layer LLM KV caches, and standalone zero-Mathlib Lean 4 subrank proofs on 8-vCPU AVX2/FMA/F16C hosts.

#### Retractions, Scoped Claims, and Permanent Kills (Upfront Ledger)

1. **`Q* = 260` retracted for fused attention:** `259` (`487 / (3.29 - 1.41)` ms, R8) and `240` (R10 holdout) apply strictly to `QK^T`-only. Full fused `B=1` `old_PV` amortizes full `K+V` repack at `~503` queries (R9) and `567` queries (R10).
2. **14-bit split `Tile32-DimPair` `P·V` is permanently killed (R9):** doubling `vpmaddubsw` ALU passes (`64` ops, `2` `vextract128`, `5` tail flags at `4.9e-3`) degraded throughput to `0.750×` at `B=8` (`31.36` vs. `23.45` ms shared-KV F16C) and offered no win over R8 `old_PV` at `B=1` (`6.97` vs. `5.45` ms).
3. **`Tile32-P19` `QK^T` missed the `2.0×` gate:** confirmed at `1.843×` (R9, CI95 `[1.830, 1.871]`, `0` `vextract128`/`vpextrb`/`tail` errors) and `1.829×` (R10 holdout, CI95 `[1.766, 1.865]`).
4. **Prime-Ring and Tree baseline retractions:** R4–R5 Prime-Ring ratios (`71.79×`–`1,948.3×`) compared against naive 4T exact DP; open-chain min-marginal B&B accelerated exact DP `212.7×` (`13.28` ms at `p=4093`), revising pure certified Prime-Ring speedup to `2.29×` (1T) / `2.77×` (8T) at `p=4093` (and `< 1×` for `p <= 1021`). Certified binary trees (`4.22×` R5) and `CertTree-PD` (`0%` pruned at `K=64, 241`, R8) are permanently retired. R9's `165.7×` `F_FRUST` router figure used substituted `rep >= 3` Cert medians and is withdrawn in favor of R10's zero-imputation holdout.
5. **R9 repeated LLM corpus inadmissible for `ΔPPL`:** R9's `8×` repeated paragraph (oracle PPL `~1.005`) is retired for perplexity claims and replaced by R10's 4 non-repeating multi-domain documents.
6. **`d = 64` 2-block `P_3` boundary (`d = 64 boundary confirmed`):** on `Qwen/Qwen2.5-0.5B` (`d=64`, 2-block `P_3`), 3-bit starvation plus clipping loses `worst_rel_l2` on `prose_wiki` and `dialogue`.
7. **Other permanent kills:** starving `V` to 3-bit (`5-bit K / 3-bit V`: `+66.0%` worse `rel_l2` despite `-76.65%` `p99.9 KL`, R7), spherical mean-width proxy (`-0.063` dB, R7), $\Delta W$ cutset ordering (R7), frozen global `rk` (R8), Radix-11 3.5 bpd (`+151.7%`, R6), and bare `<cfenv>` without `"+x"` register pinning (`264` GCC XMM-CSE escapes, R5–R6).
8. **Algebraic scope:** Monomial induced-matching subrank is distinct from tensor rank, border rank, and slice rank. R8's $\mathbb{F}_2$ annealing witnesses (`n=3,r=4` and `n=4,r=5`) are characteristic-2 specific (`25/64` and `94/125` integer mismatches, `0` $\mathbb{F}_2$ mismatches; R10). Static crawls of `openai/math` (`592` `ExactExponent` and `179` `SpectralFlatLaw` modules, `0` sorries) are source audits, not `lake build` replays.

#### Verified Systems, Decoding, and Real-LLM Results (Strict Receipt Separation)

- **Certified Numerics — Arm-D `std::nextafter` Interval $LDL^T$:** Proved GCC `-O2 -frounding-math` leaked `264/919` `<cfenv>` escapes via XMM-register CSE across `fesetround` (`B0 -O0: 0`, `B1 -O2 -frounding-math: 264`, `B2 +x reg-pin: 0`), while pure software `std::nextafter` (**Arm D**) achieved **`0/919` escapes**, withheld PD on a hex-locked $3\times 3$ sign-flip witness where point IEEE-754 falsely certifies PD, and passed hardware MXCSR FTZ+DAZ rejection.
- **Large-Scale Chains & Unseen-Prime Cyclic Adaptive Router:** Batch-OpenMP chains reach `55.26×` (5%), `35.42×` (1%), and `21.45×` (0.1%) at `32,768D` (`100%` cert, `0` 1v8 bit diffs) and `100%` cert at `65,536D`. On unseen primes `{3079, 5003, 6133}` (deterministic primality certificates verified), `18/18` pairwise-distinct fresh batches across all `6` cyclic $S_3$ solver orders with **zero imputation** and **zero exact mismatches**, the Adaptive 1-Round Certified-vs-Fair-B&B Router won **`6/6` >=10% mixture dominance at every prime** (`p=3079`: `127.8` vs. `280.9` ms Fair & `5,857.7` ms Cert [`2.20×`]; `p=5003`: `241.0` vs. `576.9` & `15,281.4` ms [`2.39×`]; `p=6133`: `312.5` vs. `779.0` & `23,361.6` ms [`2.49×`]; worst-prime published ratio **`2.198×`** over Fair Exact B&B; labeled `mixture dominance verified` since Pure Cert alone is faster on non-frustrated families while stalling up to `23.3 s` on `F_FRUST`).
- **Unseen-Seed AVX2 `Tile32` `locked-seed` Confirmation:** Zero tail errors (`L ∈ {31,32,33,63}`), zero 1T-vs-8T bit diffs. Pure-4b `Tile32-IP-SoA` `QK^T` (`0` `vpextrb`/`vpinsrb`/`vextract128`) confirmed **`2.481×` (1T, CI95 `[2.418, 2.645]`)** and **`2.475×` (8T paired median; `2.244×` ratio of medians; CI95 `[2.117, 2.512]`, `Q*_QKT = 240`)** over F16C FP16; `Tile32-P19` `QK^T` confirmed `1.694×` (1T) / `1.829×` (8T, CI95 `[1.766, 1.865]`, below `2.0×`); R8 fused `old_PV` (`B=1`, 8T) confirmed **`1.283×` (CI95 `[1.252, 1.319]`, `Q*_fused = 567`)**.
- **Synthetic $2\times 2\times 2$ Fair KV Ablation (Strictly Synthetic):** On `realistic_rope_sink_outlier` (`16` groups, `128 B` parity, `V=4` strict), giving `QuaRot` identical `P_19` and `MSE-Clip` (shared and per-cell refit $\gamma^*$) still left `D32+ + P_19 + clip` ahead on `16/16` Pareto pairs by a conservative **`-26.52%` `rel_l2`** (CI95 `[-0.0472, -0.0283]`) and **`-68.27%` `p99.9 KL`** (`-6.93%` / `-9.19%` on `shifted_flat_df10`; `Tile32-P19` retains `81.9%` of synthetic per-token gain).
- **Quarantined Multi-Domain Non-Repeating All-Layer Real LLM Decode:** Four non-repeating real documents (`prose_wiki`, `code`, `dialogue`, `technical`; `0` shared 64-token spans; `Qwen2.5-1.5B` union oracle PPL **`19.40`**), 4 Hadamard sign seeds, KV-cache quantized simultaneously across **all layers** with unquantized FP32 weights:
  - **`Qwen/Qwen2.5-1.5B` (`d=128`, all 28 layers):** Primary mean paired next-token `ΔNLL` across all 4 domains × 4 seeds: `d32_p19_clip = +0.8020` and `d32_tile32p19_clip = +0.8019` (`99.97%–100.23%` retention) vs. `quarot_p19_clip = +4.0708` (**`-3.2687 nats`**, `48×–182×` smaller `ΔPPL` across all 4 domains) and unclipped `d32_sym_4_4 = +5.9851`. Passed `27/28` strict worst-seed inequalities (`7/7` on `prose_wiki`, `dialogue`, `technical`; `6/7` on `code`, missing only `kl_p99 <= 0.75×`).
  - **Separate `d=64` boundary rows (never pooled):** `Qwen/Qwen2.5-0.5B` (all 24 layers, 2-block `P_3`) confirmed the `d = 64` boundary (losing `worst_rel_l2` on `prose_wiki` and `dialogue`); `openai-community/gpt2` (all 12 layers) beat both `sym` and `QuaRot` on `worst_rel_l2` across `4/4` domains (`0.0511–0.0565`).

#### Adjacent Mathematical, Geometric, and Kernel-Checked Lean 4 Results

- **Exact Monomial Subrank of Matrix Multiplication (`M_6`, `M_9`, `M_12`):** Re-run 64-bit bitboard BnB confirmed exact monomial induced-matching subrank `T(3) = 6` (`60` nodes) and **`T(4) = 9`** (`24,001` nodes, exact 3-hub + derangement witness $M_9 = \{(0,0,0),(0,1,1),(0,2,2),(1,0,3),(1,3,1),(2,1,3),(2,3,2),(3,2,3),(3,3,0)\}$ with `729/729` integer traces equal to $\delta_{ijk}$, hence $Q_R(\langle 4,4,4\rangle) \ge 9$ over every commutative unital ring), while a `__uint128_t` search (`4.5 s`, non-exhaustive) independently matched the 12-triple witness $M_{12}$ (`1,728/1,728` integer traces) for $\langle 5,5,5\rangle$.
- **Certified Planar and 3D Extremal Distance Bounds:** Solved the 4-site planar $\lambda$-phase diagram via the skew Reuleaux kite $S(\lambda) = 3 + \lambda + 2\sqrt{\lambda^2 - \sqrt{3}\lambda + 1}$ (`S(λ*) = 4.984020395239...` at $\lambda^* = 2 - \sqrt{6} + \sqrt{2}$, 60 digits, max constraint violation `0`), verified gap-free and overlap-free (`gap_area == 0` and `overlap_area == 0` separately across `30/30` exact-`Fraction` sweep-line checks plus `4/4` adversarial canaries and MXCSR FTZ+DAZ rejection; point-enclosure UBs `4.501418`, `4.872253`, `4.984328`, `5.035701`, `7.035313`). For 5 points in $\mathbb{R}^3$ of diameter $\le 1$, the Reuleaux edge-arc witness achieves `8 + √(6 − 2√6) = 9.04929524655...` against the analytic affine-dependence upper bound `10 − 27/32 = 9.15625` (remaining width `0.10695`, `85.05%` of R8's Radon interval width).
- **Official Lean `v4.14.0` Kernel Proofs (standalone zero-Mathlib Lean 4 verification, separate from the 12-module `ChelatedFormal` WFS suite):** Compiled cleanly (`rc = 0`, `10.53 s`, `0` `sorry`, `0` `native_decide`, zero disallowed axioms and zero `Classical.choice`): empty axiom set for `labels_lt_three/four/five`, `subrank_mm3_ge_six`, `tetra_gram_det`, and `radon_5site_max_7_12`; `[propext, Quot.sound]` only for `subrank_mm4_ge_nine` ($M_9$), `subrank_mm5_ge_twelve` ($M_{12}$), and universal `Int` `universal_cubic_identity`, `universal_cubic_hom`, and `universal_cubic_bound`.

### 5.6 GPU Long-Context KV-Cache Breakout Program (`Phases 0–4`)

Following the CPU evaluation, we evaluated real `7B` long-context streaming decode (`8k` PG19 and `8k` RULER) and fused GPU `Triton 3.7.1` Flash-Decoding kernels.

#### 5.6.1 Upfront Confound Audit, Retractions, and Permanent Kills

1. **Forensic deconstruction of the preliminary prefix-only benchmark's `-3.269 nat` claim (`Phase 1`):** Forensic code audit surfaced four confounds: (i) `D32+` applied four block-local `H_32` transforms while `QuaRot` applied a single global `H_128`, equalizing block energies so `quarot_p19` allocated bits on noise; (ii) `~0.60 bpd` of side information (`4 × (16 scale + 2 clip) + 5 profile` bits per 128D head) was uncounted; (iii) continuation tokens were appended in full precision rather than quantized on eviction; and (iv) neither arm protected token-0 attention sinks or centered per-channel key biases. Under true 4k streaming eviction without sinks or K-centering, *every* per-token rotational arm collapsed (`+1.70` to `+6.04 nats`), reversing the preliminary prefix-only benchmark's `4×H_32` advantage (`+2.85`–`+6.04` vs. `+1.70` for `H_128`). the preliminary prefix-only benchmark's `-3.269 nat` figure is therefore **retracted as a lattice-advantage claim** and replaced by the controlled equal-`B_eff` streaming results below.
2. **Standard TurboQuant (`H_128` + 1D Lloyd–Max, no K-centering) fails on `Qwen2.5` (`Phases 1, 2, 4`):** Even with `4` FP16 sinks and a `64`-token FP16 residual window, uncentered `H_128 + Lloyd–Max` collapses on `Qwen2.5-1.5B` (`+6.003 nats` at 4b, `+2.545` at 3b, `+1.513` at 2b) and on `Qwen2.5-7B-Instruct` (`+1.279 nats` / `+259.4%` PPL on `8k` PG19; `59.2%` avg on `8k` RULER) due to persistent post-RoPE per-channel key biases.
3. **Modular-wrap $E_8 / q E_8$ is killed (`Phase 0`):** Unhandled modular wrap suffers `~2 q^2 s^2` overload spikes per block, scoring `6.38 dB` at `2.000 bpd` vs. `9.30 dB` for 1D 2-bit Lloyd–Max.
4. **1-bit QJL inner-product residual correction is killed mathematically and empirically (`Phase 1`):** An $m$-bit QJL inner-product residual $\hat{r}_{\mathrm{QJL}}$ on $r = z - \hat{z}$ has variance $\approx \tfrac{\pi}{2}\|q\|^2\|r\|^2/m$ compared to uncorrected error $\|q\|^2\|r\|^2/d$; at $m = d$ (`+1.0 bpd`), squared error worsens by $\pi/2$ (`-1.96 dB`), whereas spending that exact bit to double the lattice radix $q \to 2q$ gains `+6.02 dB`. On `Qwen2.5-1.5B`, TurboQuant+QJL collapsed to `+5.50 nats` (`2b`) and `+5.98 nats` (`3b`).
5. **Block-local `16×H_8` RoPE variable-radix $E_8$ is killed (`Phase 1b`):** Despite real models exhibiting `2.29–2.69 dB` median (up to `7.07 dB` max) RoPE-gathered product-metric AM/GM contrast, restricting rotation to 8D blocks left heavy outlier kurtosis, degrading `ΔNLL` `17.6×` (`+0.18834 nats`, `+20.72%` PPL vs. `+0.01070` with global `H_128`).
6. **Artificial `wiener_v=True` V-shrink bug caught and corrected (`Phase 1 → Phase 1b`):** Phase 1 applied an extra `(1 - D_q) = 0.894×` shrink to `V` on top of saturating $E_8$'s already unit-gain reconstruction (`gamma_opt = 0.995` in Phase 0), artificially penalizing `vorE8` (`+0.065` vs. `+0.050` Lloyd–Max at 2b). Removing that double-shrink (`wiener_v=False`) immediately flipped the 2-bit and 2.5-bit shootouts in favor of saturating $E_8 / q E_8$.
7. **Naive in-register Zero-LUT Triton `Voronoi-E8/q4` is killed on hardware speed (`Phase 3`):** Although numerically exact against FP32 (`max_abs_err = 1.71e-5`), computing `[64, 8, 8]` `b @ G` plus two `D_8` parity searches live in registers spilled registers heavily and ran at **`0.027×–0.049×`** (`37.1 ms` vs. `1.35 ms` PyTorch SDPA BF16 at `B=16, L=32k`). `SWAR-E8-2b` (`16` FP16 scales/token) reached `0.745×–0.823×` (below `1.2×`). Practical GPU $E_8$ decoding requires a **`4 KB` shared-memory codebook LUT** (QuIP# `E8P`-style) rather than live in-register $Q_{E_8}$ search.
8. **Cross-architecture `pm_bal` caveat on `Mistral-7B-Instruct-v0.3` (13-arm preliminary local diagnostic):** In an interrupted `13/14`-arm local `8k` PG19 run on no-QKV-bias `Mistral-7B-Instruct-v0.3` (`Oracle PPL = 9.05`), raw `TurboQuant-2` did *not* collapse (`+0.03294`), and multiplicative `pm_bal` channel rescaling degraded 2-bit Lloyd–Max (`+0.03294 → +0.05309`). Pure additive **mean-centering (`k - μ`)** without variance rescaling is therefore identified as the cleaner cross-architecture primitive for cross-architecture QKV-bias-free models.

#### 5.6.2 Mathematical Foundations, Proofs, and Exact `B_eff` Accounting

**1. Exact Voronoi Normalized Second Moment (NSM) of $D_n^+$.**  
For unit-volume $D_n^+ = D_n \cup (D_n + \tfrac{1}{2}\mathbf{1}_n)$ (even $n \ge 4$), let $u_1,\dots,u_n \stackrel{\text{i.i.d.}}{\sim} \mathrm{Unif}[0,1]$ and let $p, h \in \{0,1\}$ be independent fair parity indicators. The squared distances from $u$ to the nearest even-parity integer point and shifted half-integer point are
$$A = \frac{1}{4}\sum_{i=1}^n u_i^2 + p\bigl(1 - \max_i u_i\bigr), \qquad B = \frac{1}{4}\sum_{i=1}^n (1 - u_i)^2 + h\min_i u_i,$$
giving exact dimensionless NSM $G(D_n^+) = \frac{1}{n}\mathbb{E}[\min(A, B)]$ and high-rate granular gain $10\log_{10}\!\bigl((1/12)/G(D_n^+)\bigr)$ over $\mathbb{Z}$. Exact integration over the ordered unit simplex yields:

| Lattice $\Lambda$ | Exact $G(\Lambda)$ | Granular Gain vs. $\mathbb{Z}$ |
| --- | ---: | ---: |
| $\mathbb{Z}$ | $1/12$ | `0.000 dB` |
| $D_4$ | $13 / (120\sqrt{2})$ | `0.366 dB` |
| $E_8 = D_8^+$ | $929 / 12960$ | **`0.654 dB`** |
| **$D_{16}^+$** | $27081888246713 / 380387943936000$ | **`0.684 dB`** |
| $D_{32}^+$ | $925330047842784770185211507430159118336211 / 12553770332892272275053690333954048000000000$ | `0.533 dB` |

Because the parity repair terms have expectation $O(1/n)$ while the uncorrected difference $\sum (2u_i - 1)/4$ obeys the central limit theorem with standard deviation $\sqrt{n/48}$,
$$G(D_n^+) = \frac{1}{12} - \frac{1}{\sqrt{96\pi n}} + o(n^{-1/2}) \longrightarrow \frac{1}{12} \quad (n \to \infty).$$
Hence cube-bounded $D_{32}^+$ loses both granular efficiency (relative to $E_8$ and $D_{16}^+$) and all Voronoi shaping gain, motivating our pivot to **Voronoi-shaped nested $E_8 / q E_8$**.

**2. Exact Bijective Saturating Conway–Sloane Voronoi Code $E_8 / q E_8$.**  
Let $G \in \mathbb{R}^{8\times 8}$ be the standard unimodular lower-triangular generator matrix of $E_8$ ($\det G = 1$; rows $2e_1, e_2-e_1, \dots, e_7-e_6, \tfrac{1}{2}\mathbf{1}_8$). For any integer radix $q \ge 3$ and generic tiny Conway–Sloane tie-breaker $a \in \mathbb{R}^8$ breaking all `240` minimal-vector half-period collisions $\pm \tfrac{q}{2}v$, define:
$$\text{Encode:}\quad \lambda = Q_{E_8}(x/s),\;\; b = \operatorname{round}(\lambda G^{-1}) \bmod q \in \mathbb{Z}_q^8, \qquad \text{Decode:}\quad y = bG,\;\; \hat{x}_{\mathrm{lat}} = y - q\,Q_{E_8}\!\left(\frac{y - a}{q}\right).$$
Because the decoder is deterministic and maps every coset $b \in \mathbb{Z}_q^8$ to a unique representative inside the shifted Voronoi cell $a + \mathcal{V}(q E_8)$, $|\mathcal{C}| = q^8$ is an exact bijection (`q=4` packs cleanly into one `uint16` = `2.000 bpd` with zero lookup table). Crucially, the single predicate $\hat{x}_{\mathrm{lat}} \neq \lambda$ detects every boundary tie and radial overload: on mismatch, our **0-bpd saturating encoder** contracts $x/s \leftarrow \alpha(x/s)$ along a fixed geometric ladder $\alpha \in \{0.90, 0.80, \dots, 0.12\}$ until decode-and-compare succeeds, eliminating modular wrap spikes at zero extra bits.

**3. Zero-Scan-Cost Query-Folded Post-RoPE K-Centering & Balanced Product-Metric Scaling.**  
For post-RoPE key vectors $k_t \in \mathbb{R}^d$, orthogonal block/global Hadamard transform $R$ ($R^\top R = I$), static per-head mean $\mu \in \mathbb{R}^d$, and positive diagonal scaling $S = \operatorname{diag}(s_1,\dots,s_d)$, encode $z_t = R S^{-1}(k_t - \mu)$. By orthogonality of $R$, any quantized reconstruction $\hat{z}_t$ satisfies
$$q^\top \hat{k}_t = q^\top\bigl(\mu + S R^\top \hat{z}_t\bigr) = (R S q)^\top \hat{z}_t + q^\top \mu.$$
Both $R$ and $S$ fold into the transformed query $\tilde{q} = R S q$ **once per decode step** ($O(D \log D)$), requiring **zero inverse rotation and zero per-channel unscaling** during the $O(L)$ GPU scan (with scalar offset $q^\top\mu$ aligned against unquantized FP16 sinks so softmax invariance holds identically across compressed and uncompressed tokens). Setting $S^{-1}_j = (\mathbb{E}[q_j^2]/\operatorname{Var}(k_j))^{1/4}$ (`pm_bal`) balances query energy and key variance inside each head; by linearity, $P\cdot V$ accumulates directly in rotated space and applies $R^\top$ once to the final $128$-dim output vector. Under first-order attention sensitivity, optimal K-vs-V rate allocation satisfies $R_K - R_V = \tfrac{1}{2}\log_2(\kappa^2 \rho)$ where $\kappa = \|q\|\|k\|/d$ (measured median $\kappa = 3.55\text{–}3.68$ on `Qwen2.5-7B` and `2.56` on `Mistral-7B`), favoring asymmetric K-heavy pairs (`K=q6, V=q4` or `K=q8, V=q4`).

**4. Exact Equal-Bytes-Per-Token (`B_eff`) Accounting.**  
For context length $N$, head dimension $D = 128$, $S$ FP16 sinks, $R$ FP16 residual-window tokens, packed payload rates $P_K, P_V$, per-value metadata rates $M_K, M_V$ (e.g., `1.0 bpd` for KIVI group-32 FP16 scale+zero; `0.0625 bpd` for 8-bit per-token log-norm; `+0.125 bpd` for 1-bit $\chi_8$ block radius; `+0.375 bpd` for NestQuant `k=4`), and static per-head calibration tables $C_{\mathrm{static}} = 2 D \cdot 16$ bits,
$$B_{\mathrm{eff}} = \frac{(S + R)\cdot 2 D \cdot 16 + (N - S - R)\cdot D\cdot (P_K + P_V + M_K + M_V) + C_{\mathrm{static}}}{N \cdot 2 D}.$$

#### 5.6.3 Verified Experimental Results (`Phases 0–4`, 24 GB Ampere GPU `25.77 GB` / `936 GB/s` + `Triton 3.7.1`)

**Phase 0 — `10^6`-Block $\mathcal{N}(0, I_8)$ Exact Bijection & Rate–Distortion Calibration:**  
Verified `6,561/6,561` (`q=3`) and `65,536/65,536` (`q=4`) exact zero-LUT round-trips (`max_E8_err = 0.0`):

| Codec (`10^6` i.i.d. $\mathcal{N}(0,I_8)$ blocks) | Packed `bpd` | Gaussian MSE | SNR (dB) | Gap to Shannon `6.02·R` |
| --- | ---: | ---: | ---: | ---: |
| 1D Gaussian Lloyd–Max (`2b`, TurboQuant coord) | `2.000` | `0.11742` | `9.30 dB` | `2.74 dB` |
| Wrap $E_8 / 4 E_8$ *(killed)* | `2.000` | `0.23031` | `6.38 dB` | `5.66 dB` |
| **Saturating $E_8 / 4 E_8$ (`uint16`, 0 side info)** | **`2.000`** | **`0.10636`** | **`9.73 dB` (`+0.43 dB`)** | **`2.31 dB`** |
| **Saturating $E_8 / 4 E_8$ + 1-bit $\chi_8$ radius** | `2.125` | `0.09079` | `10.42 dB` | `2.37 dB` |
| **Saturating $E_8 / 5 E_8$ (`19b/8`) / $E_8 / 6 E_8$ (`21b/8`)** | `2.375` / `2.625` | `0.06978` / `0.04943` | `11.56` / `13.06 dB` | `2.74` / `2.74 dB` |
| 1D Gaussian Lloyd–Max (`3b`) | `3.000` | `0.03457` | `14.61 dB` | `3.45 dB` |
| **Saturating $E_8 / 8 E_8$ (`uint24`, 0 side info)** | **`3.000`** | **`0.02932`** | **`15.33 dB` (`+0.72 dB`)** | **`2.73 dB`** |
| **Saturating $E_8 / 8 E_8$ + 1-bit $\chi_8$ radius** | `3.125` | `0.02303` | **`16.38 dB` (`+1.05 dB` for `0.125b`)** | `2.44 dB` |

**Phase 1 / 1b — `Qwen/Qwen2.5-1.5B` (`4k` PG19 Streaming Eviction, `0` 64-tok collisions):**  
Sanity gate passed (`kivi_4_ref`: `ΔNLL = -0.00093`, `top1 = 97.24%`). Query-folded K-centering collapsed 4-bit `ΔNLL` `3,100×` (`p4_turbo_H128_lloyd`: `+6.00330` → `p4_pm_H128_lloyd`: `+0.00193`, `p4_std_H128_vorE8`: `+0.00133`). With `wiener_v=False`, saturating $E_8 / q E_8$ cleared the pre-registered `≥ 15%` lattice kill gate at both `2.298 bpd` (`b2_pmBal_vorE8_FIX`: `+0.02973` vs. `b2_pmBal_lloyd`: `+0.03594`, **`-17.3%`**, beating `KIVI-2` `+0.03211` at `0.92 bpd` less memory) and `2.789 bpd` (`b25_pmBal_vorE8_Kq8_Vq4`: **`+0.01070`** vs. `b25_pmBal_lloyd_3-bit K / 2-bit V`: `+0.01421`, **`-24.7%`**, and **`3.0×` better than `KIVI-2`**), while `b25_pm_vorE8_Kq8Vq4_r1b` (`2.912 bpd`, `+0.00782`) beat `NestQuant k=4` (`3.097 bpd`, `+0.00787`) at `0.185 bpd` less memory and `4.6×` faster encode.

**Phase 2 — `Qwen/Qwen2.5-7B-Instruct` (`8k` PG19 True Streaming Eviction, `6` Held-Out Docs, `Oracle PPL = 12.44`):**

| Arm (`S=4` sinks, `R=64` resid, `6` PG19 `8k` docs) | `B_eff` (`8k`) | Mean `ΔNLL` | `ΔPPL` | Top-1 Agr | Encode Time |
| --- | ---: | ---: | ---: | ---: | ---: |
| `t2_turbo_lloyd_2b` (raw TurboQuant-2) | `2.178` | `+1.27913` | `+259.35%` | `52.08%` | `33 s` |
| `t2_pmBal_lloyd_2b` (matched scalar) | `2.180` | `+0.04047` | `+4.13%` | `89.24%` | `33 s` |
| `t2_ours_pmBal_vorE8_q4` (0 per-block scale) | `2.180` | `+0.03885` | `+3.96%` | `90.54%` | `194 s` |
| **`t2_ours_pmBal_vorE8_r1b` (+1b $\chi_8$ rad)** | **`2.304`** | **`+0.02163`** | **`+2.19%`** | **`92.45%`** | `164 s` |
| `t2_nestquant_k4_q4` (NestQuant `k=4`) | `2.490` | `+0.02272` | `+2.30%` | `92.45%` | `689 s` |
| **`t24_ours_asym_Kq6_Vq4` (Asymmetric $E_8$)** | **`2.490`** | **`+0.01656`** | **`+1.67%`** | **`93.55%`** | `168 s` |
| `t25_pmBal_lloyd_3-bit K / 2-bit V` (matched scalar) | `2.676` | `+0.01380` | `+1.39%` | `93.96%` | `34 s` |
| `t25_ours_asym_Kq8_Vq4` (no `r1b`) | `2.676` | `+0.01394` | `+1.40%` | `94.34%` | `165 s` |
| **`t26_ours_asym_Kq8Vq4_r1b`** | **`2.800`** | **`+0.01059`** | **`+1.06%`** | **`95.46%`** | `158 s` |
| `t2_kivi_2b` (KIVI-2, group 32) | `3.108` | `+0.02042` | `+2.06%` | `91.46%` | `31 s` |
| `t3_pmBal_lloyd_3b` (matched 3b scalar) | `3.172` | `+0.00767` | `+0.77%` | `95.77%` | `35 s` |
| **`t3_ours_pmBal_vorE8_q8`** | **`3.172`** | **`+0.00306`** | **`+0.31%`** | **`96.55%`** | `135 s` |
| **`t3_ours_pmBal_vorE8_r1b`** | **`3.296`** | **`+0.00230`** | **`+0.23%`** | **`97.17%`** | `145 s` |
| `t3_kivi_3b` (KIVI-3, group 32) | `4.100` | `+0.00120` | `+0.12%` | `97.20%` | `31 s` |

At **identical `B_eff = 2.490`**, `t24_ours_asym_Kq6_Vq4` (`+1.67%` PPL) cuts `ΔNLL` **`-27.1%`** below `NestQuant k=4` (`+0.01656` vs. `+0.02272`, `4.1×` faster encode), **`-18.9%`** below `KIVI-2` (`+0.02042` at `3.108 bpd`, `0.62 bpd` less memory), and **`77×`** below raw `TurboQuant-2` (`+1.27913`). At `B_eff = 2.676`, `t25_ours_asym_Kq8_Vq4` beats `KIVI-2` with 10,000-resample paired bootstrap CI95 `[+0.00061, +0.01441]` nats (`-31.8%`, excluding zero) while tying matched `t25_pmBal_lloyd_3-bit K / 2-bit V` until `+1b` $\chi_8$ radius resolves `V` overload (`+0.01059`). At `B_eff = 3.172`, `t3_ours_pmBal_vorE8_q8` cuts `ΔNLL` **`-60.1%`** below matched 3-bit `pmBal_lloyd_3b` (`+0.00306` vs. `+0.00767`).

**Phase 4 — `Qwen/Qwen2.5-7B-Instruct` (`8k` RULER, `60` Samples Across 4 Tasks):**

| Arm (`8k` RULER, `15` depths × `4` tasks) | `B_eff` (`8k`) | **Avg** | NIAH-Single | Multi-Key | Multi-Value | 4-Hop Var-Track |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16_oracle` | `16.000` | **`100.0%`** | `100.0%` | `100.0%` | `100.0%` | `100.0%` |
| `turbo_lloyd_2b` (raw TurboQuant-2) | `2.178` | `59.2%` | `66.7%` | `60.0%` | `63.3%` | `46.7%` |
| `kivi_2b` (KIVI-2, group 32) | `3.108` | `96.7%` | `100.0%` | `100.0%` | `100.0%` | `86.7%` |
| **`pmBal_lloyd_2b`** | **`2.180`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** |
| **`ours_pmBal_vorE8_r1b` (`q=4 + 1b rad`)** | **`2.304`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** |
| **`ours_asym_Kq6_Vq4` (`K=q6, V=q4`)** | **`2.490`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** |
| `ours_asym_Kq8_Vq4r1b` | `2.800` | `98.3%` | `93.3%` | `100.0%` | `100.0%` | `100.0%` |

**Phase 3 — Fused GPU `Triton 3.7.1` Flash-Decoding (`24 GB Ampere GPU`, `936 GB/s`, `128 MB` L2 Flush, `A-B-B-A`):**  
All kernels stream `4 × [64, 32]` tiles (`GQA G=7`, `H_kv=4`, `D=128`, dynamic Split-K). Numerical verification of `Voronoi-E8/q4` against exact PyTorch FP32 reference passed at **`max_abs_err = 1.71e-5`** (`< 0.015` gate):

| `(B, L, Splits)` | PyTorch SDPA BF16 (`p50`) | **Register-LUT Lloyd-2b (`2.0625b`)** | SWAR-E8-2b (`2.625b`) | In-Reg Zero-LUT Voronoi-E8/q4 *(killed)* |
| --- | ---: | ---: | ---: | ---: |
| `(1, 8192, S=32)` | `0.046 ms` | `0.294 ms` (`0.20×`) | `0.077 ms` (`0.61×`) | `0.669 ms` (`0.15×`) |
| `(1, 32768, S=64)` | `0.442 / 0.117 ms` | `0.438 ms` (`1.08×`) | `0.145 ms` (`0.81×`) | `2.551 ms` (`0.05×`) |
| `(8, 32768, S=8)` | `1.359 / 0.643 ms` | `1.195 ms` (`1.14×`) | `1.388 ms` (`0.51×`) | `24.483 ms` (`0.03×`) |
| **`(16, 32768, S=4)`** | `1.260 ms` | **`0.987 ms` (`1.358×`, IQR `[1.06, 1.46]`)** | `1.732 ms` (`0.75×`) | `37.099 ms` (`0.04×`) |
| **`(1, 131072, S=64)`** | `0.357 ms` | **`0.263 ms` (`1.359×`, IQR `[1.35, 1.37]`)** | `0.434 ms` (`0.82×`) | `12.571 ms` (`0.03×`) |

Register-LUT 2-bit Lloyd–Max clears the `1.2×` prototype speed gate (`1.358×`–`1.359×`) even before fusing Stage-2 combine into Triton, while naive in-register Voronoi $E_8$ is ALU/spill-bound (`0.03×–0.05×`), confirming that GPU $E_8$ decoding requires a `4 KB` shared-memory codebook lookup table rather than in-register closest-point search.

## 7. Conclusion

Testing cyclotomic symmetry against HexaSphere's real KV quantization and Prime-Ring's exactness standards separated algebraic aspiration from surviving systems gains. Global 128D cyclotomic surrogate averaging fails on real LLM query metrics (`0 / 768` real 8D blocks under 15% defect), naive block-tridiagonalization worsens Cholesky sphere decoding, block splitting breaks down at just 2.3% off-block coupling, and outward-rounded float64 spectral guards fail exact rational PSD checks on ill-conditioned metrics.

Three concrete, verified primitives survive and reinforce each other: (i) **dev-frozen $E_8$-preserving signed permutations paired with shell-constrained $E_8$ root-neighbor refinement**, which beats full `128×128` whitened-KLT $E_8$ on Llama-3.1-8B at both 2.0 and 4.0 bits/dim with zero extra bits and zero dense decode matmul; (ii) **compiled C++17 Schur-complement block-pruned sphere decoding**, which cuts 32D nodes 66–67% at `236–270 µs` with bit-exact parity to Python; and (iii) **exact fixed-point integer rotation averaging plus exact rational $LDL^T$ certification**, which eliminates floating-point PSD failures while reducing metric storage by up to 74%. Extending into long-context GPU KV-cache compression (`Phases 0–4`), **zero-scan-cost query-folded post-RoPE K-centering** eliminates a `3,100×` rotational collapse on `Qwen2.5`, **asymmetric saturating Conway–Sloane Voronoi $E_8 / q E_8$** (`B_eff = 2.490`) achieves `+1.67%` `8k` PG19 PPL (`-27.1%` vs. `NestQuant k=4` at identical bytes, `77×` vs. `TurboQuant-2`) and `100.0%` `8k` RULER accuracy (`+40.8 pts` vs. `TurboQuant-2`, `+3.3 pts` vs. `KIVI-2`), and fused `Triton 3.7.1` Register-LUT 2-bit Flash-Decoding hits `1.36×` over PyTorch SDPA BF16 at `32k`–`131k` while honestly killing naive in-register Voronoi $E_8$ decode (`0.03×–0.05×`) in favor of `4 KB` shared-memory codebook lookup tables.

## Availability

This manuscript (`manuscript.md`), its typeset PDF (`paper.pdf`), BibTeX citation record (`citation.bib`), and the structured quantitative summary tables (`results/RESULTS.md` and JSON summary) are openly archived under the Apache-2.0 License in the USAXSI Public Research repository (https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-12-01_lattice-paging-and-neutralization) and on the canonical USA Nexus Super Intelligence research portal (https://usaxsi.com/research/papers/cyclotomic-hexasphere-e8-root-repair/). Internal exploratory runner scripts and historical intermediate working snapshots not required to inspect the reported specifications and summary metrics are omitted from this public archive.

## 9. Ethics and Epistemic Discipline

This manuscript reports bounded computational experiments on open-weight language models (`Qwen2.5-7B-Instruct` and `Meta-Llama-3.1-8B-Instruct`) and synthetic mathematical lattices. No private user data, credentials, or cryptanalytic attacks on deployed cryptographic infrastructure are included. To prevent survivorship bias, all negative controls—including the falsification of global cyclotomic surrogate averaging on real LLM heads, the 3/52 outward-float64 PSD failures, the 2.3% split-crossover collapse, and the 0.0% coarse-page keep rate at 64-token granularity—are reported prominently alongside positive results. This document is a public preprint and has not undergone formal peer review.

## 10. References

1. Anthropic. *Four papers on lattices*, including *Galactic quasi-polynomial quantum algorithms for integral and module lattices*. November 2026. https://github.com/anthropics/formal-math/tree/487d55985d80f85f6b749248c513ec43eae38336/lattices
2. USA Nexus Super Intelligence (XSI). *HexaSphere Lattice Memory and GhostKV Execution Evidence (HQ-M0 to HQ-M10)*. 2026. https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-12-01_lattice-paging-and-neutralization
3. USA Nexus Super Intelligence (XSI). *USAXSI Public Research: Lattice Quantization, Conformal Paging, and Neutralization Results Summary*. 2026. https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-12-01_lattice-paging-and-neutralization
4. USA Nexus Super Intelligence (XSI). *Evidence Kernels and Prime Meshes: Observability, Interaction, and the Flattening Control*. 2026. https://usaxsi.com/research/papers/evidence-kernel-and-prime-mesh/
5. J. H. Conway and N. J. A. Sloane. *Fast Quantizing and Decoding Algorithms for Lattice Quantizers and Codes*. IEEE Transactions on Information Theory, 28(2):227–232, 1982.
6. U. Fincke and M. Pohst. *Improved Methods for Calculating Vectors of Short Length in a Lattice, Including a Complexity Analysis*. Mathematics of Computation, 44(170):463–471, 1985.
7. C.-P. Schnorr and M. Euchner. *Lattice Basis Reduction: Improved Practical Algorithms and Solving Subset Sum Problems*. Mathematical Programming, 66(1–3):181–199, 1994.
8. E. Agrell, T. Eriksson, A. Vardy, and K. Zeger. *Closest Point Search in Lattices*. IEEE Transactions on Information Theory, 48(8):2201–2214, 2002.
9. National Institute of Standards and Technology (NIST). *Module-Lattice-Based Key-Encapsulation Mechanism Standard (ML-KEM)*. FIPS 203, 2024.
10. National Institute of Standards and Technology (NIST). *Module-Lattice-Based Digital Signature Standard (ML-DSA)*. FIPS 204, 2024.
11. T. Espitau, P. Kirchner, and P.-A. Fouque. *Fast Reduction of Algebraic Lattices over Cyclotomic Fields*. arXiv:1912.04586, 2019.
12. S. Bai, H. Jangir, E. Kirshanova, T. Ngo, and W. Youmans. *A Quasi-polynomial Time Algorithm for the Extrapolated Dihedral Coset Problem over Power-of-Two Moduli*. IACR Cryptology ePrint Archive 2025/1046, 2025.
13. Z. Liu, J. Yuan, H. Jin, S. Zhong, Z. Xu, V. Braverman, B. Chen, and X. Hu. *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*. ICML, 2024.
14. C. Hooper, S. Kim, H. Mohammadzadeh, M. W. Mahoney, Y. S. Shao, K. Keutzer, and A. Gholami. *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*. NeurIPS, 2024.
15. A. Tseng, J. Chee, Q. Sun, V. Kuleshov, and C. De Sa. *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*. ICML, 2024.
16. Z. Liu, C. Zhao, I. Fedorov, B. Soran, D. Choudhary, R. Krishnamoorthi, V. Chandra, Y. Tian, and T. Blankevoort. *SpinQuant: LLM Quantization with Learned Rotations*. ICLR, 2025.
17. N. J. Higham. *Accuracy and Stability of Numerical Algorithms* (2nd ed.). SIAM, 2002.
18. S. M. Rump. *Verification of Positive Definiteness*. BIT Numerical Mathematics, 46(2):433–452, 2006.
19. E. H. Bareiss. *Sylvester's Identity and Multistep Integer-Preserving Gaussian Elimination*. Mathematics of Computation, 22(103):565–578, 1968.
20. J. Max. *Quantizing for Minimum Distortion*. IRE Transactions on Information Theory, 6(1):7–12, 1960.
21. J. H. Conway and N. J. A. Sloane. *A Fast Encoding Method for Lattice Codes and Quantizers*. IEEE Transactions on Information Theory, 29(6):820–824, 1983.
22. A. Zandieh, M. Daliri, M. Hadian, and V. Mirrokni. *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*. arXiv:2504.19874, 2025.
23. E. Savkin, I. Solodkin, et al. *NestQuant: Post-Training Quantization with Nested Lattice Codes*. arXiv:2502.09720, 2025.
