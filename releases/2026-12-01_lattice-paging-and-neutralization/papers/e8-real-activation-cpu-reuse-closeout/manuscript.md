# Closing the CPU E8 Codeword-Reuse Lane on Real LLM Activations: Six-Stage Empirical Falsification, GCC/Clang Branch-vs-CMOV Assembly Forensics, Sphere/Facet Pricing, and Two-CPU Admission Sweeps Across 589,824 Eight-Dimensional Activation Blocks

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-12-01 (`Cohort 2026-12-01`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-12-01_lattice-paging-and-neutralization`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/e8-real-activation-cpu-reuse-closeout/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research

## Abstract

When streaming real Transformer post-RoPE key activations into an 8-dimensional $E_8$ lattice quantizer on CPU, an appealing systems hypothesis is **certified temporal codeword reuse**: if a current scaled key block $x_t \in \mathbb{R}^8$ lands inside the Voronoi cell $\mathcal{V}(c)$ of a recently decoded codeword $c \in E_8$ (within the last 32 tokens of the same layer/head/block stream), verifying membership via the inscribed-sphere certificate $\|x_t - c\|_2^2 < \frac{1}{2}$ or the exact 240-root Voronoi facet certificate $\max_{r \in \Phi(E_8)} |r^\top(x_t - c)| < 1$ could skip direct $E_8$ decoding while preserving **bit-exact identical codewords**.

We report the complete Six-Stage experimental falsification and machine-level closeout of CPU $E_8$ codeword reuse on unforced real post-RoPE [10] keys from pinned `Qwen/Qwen2.5-0.5B` [8] (layers 5, 12, and 20; both KV heads; 48 eight-dimensional blocks per token; **156 distinct WikiText-2 [7] articles** across all six evaluation stages; `mattmre/USAXSI-Public-Research`):

1. **Stage 1 (`e8-echo`): Real-Activation Recurrence Ceiling and Learned-Lag Failure.** Across 24 unseen 192-token articles (`221,184` blocks), an oracle inspecting the last 32 positions found an exact historical codeword match on **17.56%** of blocks (4.29% at lag 1), yet a development-frozen learned non-immediate lag certified only **0.75%** (sphere) and **2.11%** (facet), running at **0.74×** (`95% CI [0.71, 0.77]`) and **0.61×** (`[0.58, 0.64]`) direct streaming speed as fallback consumed 70.8%–84.9% of instrumented time.
2. **Stage 2 (`e8-selector32`): 32-Token 64-Bucket Fingerprint Index.** A compiled C++ four-sign-bit hash table over the 32-token history certified 3,645 hits (+70 over lag-1 sphere's 3,575) across 24 fresh articles (`221,184` blocks), yet ran at **0.827×** (`[0.820, 0.834]`) direct speed and **0.885×** (`[0.877, 0.893]`) previous-token speed, losing on **24/24 articles**. Exhaustive 32-position scanning certified 39,449 matches at **0.145×** direct speed (6.90× slower).
3. **Stage 3 (`e8-angle-gate`): Consecutive-Key Cosine Gating.** Eight-coordinate cosine against the previous key enriched any 32-token match (`24.85%` vs. `17.69%` matched random, `1.404×`), but *anti-enriched* matches occurring solely 2–32 tokens back (`11.86%` vs. `13.35%`, `0.888× [0.868, 0.909]`). The development-selected two-coordinate cosine rule achieved `1.038×` on CPU 1 but collapsed to `0.983×` on CPU 2, losing to **random admission** on both CPUs (`0.988×`, `0.980×`) and to its own **closed gate** (`0.986×`).
4. **Stage 4 (`e8-older-candidate`): Joint Angle-and-Magnitude Scoring vs. Older Cell Centers.** Comparing $x_t$ directly against a proposed older codeword $c$ via $S(x,c) = 1 - \|x-c\|^2 / (\|x\|^2 + \|c\|^2)$ found 2,235 older-only matches in 10,450 checks (13.12× random), beaten by plain squared distance (2,608 matches). Both trailed **random admission** (`1.075×` / `1.080×`) and the **closed joint gate** (`1.019×`) on two CPUs—exposing a mysterious apparent `1.046×–1.080×` advantage of closed/random reuse kernels over the standalone direct loop.
5. **Stage 5 (`e8-distance-control`): Same-Binary Open-vs-Closed Control and Four-Way Switch Decomposition.** Testing the exact same compiled function with open vs. closed (`cut = -1`) squared-distance cutoffs on 24 fresh articles (`221,184` blocks, 3,311 certified hits) proved that opening the gate was **2.76% and 2.06% slower** (`0.9731×`, `0.9798×`) on **24/24 articles** across two CPUs. A four-way switch control (`open/closed × copy/force-decode`) uncovered a **`+9.96 ns/blk` copy-permission timing shift even at zero admissions**; subtracting it showed reuse saved only **`1.27 ns/blk [0.17, 2.28]`** against a **`+3.39 ns/blk [2.31, 4.27]`** checking cost.
6. **Stage 6 (`e8-closed-sphere-sweep`): Machine-Level Assembly Forensics, 12-Arm Williams-Square Sphere/Facet Pricing, and Two-CPU `0%–20%` Sweep (`589,824` Blocks).** Disassembling `g++ 13.3.0` and `clang++ 18.1.3` binaries **solved the closed-loop paradox completely**: across `221,184` real blocks, the $E_8 = D_8 \cup (D_8 + \frac{1}{2}\mathbf{1})$ integer-vs-half-integer coset split (`a <= b ? integer : halves`) hits **110,938 / 221,184 (50.16%)** with adjacent toggle rate **0.4971**—maximally unpredictable for a CPU branch predictor. GCC 13.3.0 emitted a data-dependent branch (`vcomisd` + `jb`/`jnb`) in direct loops and in the unswitched `reuse=0` diagnostic half, while emitting branchless `cmov` inside `older_route` and `reuse=1`. Forcing GCC to share `nearest_noinline` (`0.9435×` / `0.9343×`, 0–2/24 wins) or compiling unmodified C++ with **Clang 18.1.3** (branchless `cmovaeq` everywhere) **completely inverted the gap**: `direct_standalone` beat `orig_closed` on **24/24 articles (`0.9482×`, `108.22` vs. `114.13 ns/blk`)** and erased the `+10–15 ns/blk` switch artifact (`-0.57` to `+0.07 ns/blk`). Early-exit squared-distance summation was **13–15% slower on 24/24 articles** (`+18–24 ns/blk` unpredictable branch cost); sphere-only checks surrendered 56.4% of hits (`1,444` vs. `3,311`) and still lost to closed (`0.9932×` GCC, `0.9947×` Clang) and Clang direct (`0.9556×`). Finally, a `0%–20%` admission sweep on **24 brand-new 512-token articles (`589,824` blocks)** across **AMD EPYC 7B12** and **Intel Xeon** confirmed **no positive admission rate's 95% CI lower bound exceeded `1.00×` over the closed loop** (and every positive rate remained slower than Clang branchless direct decoding, `0.9721×–0.9730×` even at `1%`), closing the CPU $E_8$ reuse lane permanently.

**Keywords:** E8 lattice quantization; Voronoi cell certificates; codeword reuse falsification; compiler microbenchmark forensics; branchless CMOV; GCC vs Clang codegen; Williams-square ablation; real LLM KV activations

## 1. Introduction

Lattice vector quantization using the 8-dimensional Gosset lattice $E_8$ achieves optimal 8D sphere packing and a normalized second moment $G(E_8) \approx 0.071682$—yielding significant rate-distortion gains over scalar quantization for LLM KV caches (see companion preprint [cyclotomic-hexasphere-e8-root-repair](https://usaxsi.com/research/papers/cyclotomic-hexasphere-e8-root-repair/)). On CPU, exact $E_8$ nearest-point decoding via Conway and Sloane's fast decoder [1] takes roughly 108–127 nanoseconds per 8D block when properly compiled, because it evaluates two $D_8$ cosets (integer and half-integer), enforces even coordinate sum parity on each, and selects the closer coset.

Because real Transformer attention keys exhibit strong local temporal autocorrelation—especially in long text streams with repeated tokens, syntactic templates, and attention sinks—a natural optimization hypothesis arose from our earlier synthetic periodic decoding experiments: **if an incoming 8D post-RoPE key block $x_t$ maps to the same $E_8$ Voronoi cell as a previously decoded block $c$ in the same stream's recent 32-token history, can we certify $x_t \in \mathcal{V}(c)$ faster than calling the direct Conway–Sloane decoder?**

For any such cache to be **mathematically lossless** (producing bit-for-bit identical codewords to direct $E_8$ decoding on 100% of blocks), it must satisfy three stringent requirements: (1) a cheap *proposal rule* that identifies a plausible historical codeword $c$ without scanning all 32 slots; (2) a sound *geometric membership certificate* guaranteeing $c = \arg\min_{v \in E_8} \|x_t - v\|_2^2$ with zero false positives; and (3) a *net wall-clock speedup* over an equally well-compiled direct $E_8$ baseline when every scaling, lookup, distance, certification, fallback, and write operation is charged inside the timer.

What began as a straightforward timing test evolved into a **Six-Stage forensic investigation** across **156 distinct WikiText-2 articles**, two CPU architectures, and two C++ compilers—not only conclusively falsifying CPU $E_8$ codeword reuse on real activations, but uncovering a textbook **compiler-codegen microbenchmark hazard** (`50.16%` maximally unpredictable $D_8$ coset branch vs. branchless `cmov` under GCC 13.3.0) that initially disguised a net slowdown as a spurious `1.05×–1.15×` speedup. Documenting both the geometric proofs and the machine-level forensic resolution provides a permanent methodological benchmark for systems ML evaluation.

## 2. Related Work

### 2.1 Conway–Sloane $E_8$ decoding and Voronoi geometry

Conway and Sloane [1,2] showed that $E_8 = D_8 \cup (D_8 + \frac{1}{2}\mathbf{1}_8)$ admits an exact $O(d)$ nearest-point decoder requiring only coordinatewise rounding, parity flip of the coordinate with maximum rounding discrepancy, and comparison of two squared distances $a = \|x - c_{\mathrm{int}}\|_2^2$ and $b = \|x - c_{\mathrm{half}}\|_2^2$. The Voronoi cell $\mathcal{V}(0)$ of $E_8$ is the dual (Voronoi) polytope of the Gosset root polytope $4_{21}$, bounded by 240 facets orthogonal to the 240 minimal vectors (roots) $\Phi(E_8)$ of squared norm 2 [2,3].

### 2.2 Temporal reuse, memoization, and vector-quantization acceleration

Caching and memoization accelerate high-dimensional nearest-neighbor search when direct decoding costs microseconds to milliseconds (e.g., high-rank Babai/Fincke–Pohst sphere decoding in 32D–256D coupled modules, where our companion preprint [cyclotomic-hexasphere-e8-root-repair](https://usaxsi.com/research/papers/cyclotomic-hexasphere-e8-root-repair/) measured 236–270 $\mu\text{s}$ per 32D search). By contrast, uncoupled 8D Euclidean $E_8$ decoding executes in **~108 ns** on modern x86-64 CPUs—a regime where even a single branch misprediction (~15–20 cycles, ~6–9 ns) or hash-table probe dominates the entire arithmetic budget.

### 2.3 Microbenchmark traps, compiler code generation, and balanced timing designs

Mytkowicz et al. [4] and Curtsinger & Berger [5] demonstrated that code layout, alignment, inlining, and compiler heuristics routinely induce 5%–15% systematic timing shifts that exceed genuine algorithmic effects. Williams squares [6] balance both order position and immediate predecessor carryover across benchmark arms, while cross-compiler (`GCC` vs. `Clang`) and `-falign-functions=64 -falign-loops=64` controls alongside `objdump` inspection isolate compiler-induced branch/CMOV asymmetries from genuine algorithmic speedups.

## 3. Exact Voronoi Geometry and Soundness Proofs for $E_8$ Reuse Certificates

### 3.1 Definition of $E_8$ and its 240 Minimal Vectors

Recall the standard coordinate realization of $E_8 \subset \mathbb{R}^8$:

$$
E_8 \;=\; D_8 \,\cup\, \bigl(D_8 + \tfrac{1}{2}\mathbf{1}_8\bigr), \qquad
D_8 \;=\; \Bigl\{\, z \in \mathbb{Z}^8 \;\Big|\; \sum_{i=1}^{8} z_i \equiv 0 \pmod{2} \,\Bigr\}.
$$

The minimal nonzero squared norm in $E_8$ is $\lambda_1(E_8)^2 = 2$, achieved by the **240 roots** $\Phi(E_8) = \Phi_{\mathrm{int}} \cup \Phi_{\mathrm{half}}$:
- **112 integer roots ($\Phi_{\mathrm{int}}$):** all permutations of $(\pm 1, \pm 1, 0, 0, 0, 0, 0, 0)$ ($4 \binom{8}{2} = 112$).
- **128 half-integer roots ($\Phi_{\mathrm{half}}$):** all vectors $(\pm \frac{1}{2})^8$ with an even number of minus signs ($2^7 = 128$).

### 3.2 Exact Inscribed-Sphere and Facet-Certificate Soundness

Let $c \in E_8$ be a proposed historical codeword, $x \in \mathbb{R}^8$ the current scaled key vector, and $d = x - c \in \mathbb{R}^8$ the residual vector.

**Theorem 1 (Exact $E_8$ Voronoi Cell Membership Certificates).** *Let $c \in E_8$ and $d = x - c$. Then:*
1. *(Inscribed-Sphere Sufficient Condition).* *If $\|d\|_2^2 < \frac{1}{2}$, then $c$ is the unique nearest $E_8$ lattice point to $x$.*
2. *(Exact 240-Root Facet Necessary and Sufficient Interior Condition).* *$x$ lies in the open Voronoi cell $\operatorname{int}(\mathcal{V}(c))$ if and only if:*

$$
\max_{1 \le i < j \le 8} \bigl(|d_i| + |d_j|\bigr) \;<\; 1 \qquad \text{and} \qquad \max_{\substack{\sigma \in \{\pm 1\}^8 \\ \prod \sigma_i = +1}} \frac{1}{2} \sum_{i=1}^{8} \sigma_i d_i \;<\; 1.
$$

*Moreover, the second condition is computed in $O(8)$ time without enumerating 128 roots: let $S = \sum_{i=1}^8 |d_i|$ and let $p \in \{0, 1\}$ be the parity of the number of negative coordinates of $d$ (with zeros treated as either sign). Then:*

$$
\max_{\substack{\sigma \in \{\pm 1\}^8 \\ \prod \sigma_i = +1}} \frac{1}{2} \sum_{i=1}^{8} \sigma_i d_i \;=\;
\begin{cases}
\tfrac{1}{2} S, & \text{if } p = 0 \text{ (or } \exists\, i : d_i = 0\text{)}, \\
\tfrac{1}{2} \bigl(S - 2 \min_{i} |d_i|\bigr), & \text{if } p = 1 \text{ and all } d_i \neq 0.
\end{cases}
$$

*Proof.* Because $E_8$ is an additive group, $c$ is the unique nearest lattice point to $x$ iff $0$ is the unique nearest lattice point to $d = x - c$, i.e., $\|d\|_2^2 < \|d - v\|_2^2 \iff 2 v^\top d < \|v\|_2^2$ for every $v \in E_8 \setminus \{0\}$.
- For (1): Every $v \in E_8 \setminus \{0\}$ has $\|v\|_2 \ge \sqrt{2}$, so by Cauchy–Schwarz $2 v^\top d \le 2 \|v\|_2 \|d\|_2 < 2 \|v\|_2 \cdot \frac{1}{\sqrt{2}} = \sqrt{2} \|v\|_2 \le \|v\|_2^2$. Thus the open ball of radius $r_{\mathrm{in}} = 1/\sqrt{2}$ (squared radius $1/2$) lies strictly inside $\operatorname{int}(\mathcal{V}(0))$.
- For (2): The Voronoi-relevant vectors of $E_8$ are precisely the 240 minimal roots $\Phi(E_8)$ [2], each with $\|r\|_2^2 = 2$, so the defining strict inequalities are $r^\top d < 1$ for all $r \in \Phi(E_8)$. Since $\Phi(E_8) = -\Phi(E_8)$, this is equivalent to $|r^\top d| < 1$. Over $\Phi_{\mathrm{int}}$, $\max |r^\top d| = \max_{i < j} (|d_i| + |d_j|)$ equals the sum of the two largest magnitudes $|d|_{(1)} + |d|_{(2)}$. Over $\Phi_{\mathrm{half}}$, choosing $\sigma_i = \operatorname{sign}(d_i)$ maximizes $\sum \sigma_i d_i$ at $S = \sum |d_i|$; if the number of negative coordinates is even, this sign vector is already in $\Phi_{\mathrm{half}}$; if odd, flipping the single coordinate of minimum magnitude $|d|_{(8)}$ restores even parity with minimal loss $2|d|_{(8)}$. In floating point, all kernels enforce a conservative safety margin `1 - 1e-12` (and `0.5 - 1e-12` for sphere) so boundary ties fall back deterministically to the direct decoder, guaranteeing **0/N codeword discrepancies** against reference NumPy $E_8$ decoding. $\square$

### 3.3 Exact Break-Even Condition for Certified Reuse

Let $T_{\mathrm{direct}}$ be the per-block execution time of the branchless direct $E_8$ decoder, $p_{\mathrm{adm}} \in [0, 1]$ the gate admission rate, $p_{\mathrm{hit}} \le p_{\mathrm{adm}}$ the certified reuse hit rate, $c_{\mathrm{gate}}$ the unconditional per-block gating/lookup overhead paid on *every* block, and $c_{\mathrm{check}}$ the conditional verification cost paid on admitted blocks. Expected per-block time under reuse is:

$$
T_{\mathrm{reuse}} \;=\; c_{\mathrm{gate}} + p_{\mathrm{adm}} c_{\mathrm{check}} + (1 - p_{\mathrm{hit}}) T_{\mathrm{direct}}
\;=\; T_{\mathrm{direct}} + c_{\mathrm{gate}} + p_{\mathrm{adm}} c_{\mathrm{check}} - p_{\mathrm{hit}} T_{\mathrm{direct}}.
$$

Reuse beats direct decoding ($T_{\mathrm{reuse}} < T_{\mathrm{direct}}$) if and only if:

$$
p_{\mathrm{hit}} \cdot T_{\mathrm{direct}} \;>\; c_{\mathrm{gate}} + p_{\mathrm{adm}} \cdot c_{\mathrm{check}}
\qquad \Longleftrightarrow \qquad
\text{Precision } \frac{p_{\mathrm{hit}}}{p_{\mathrm{adm}}} \;>\; \frac{c_{\mathrm{check}} + c_{\mathrm{gate}} / p_{\mathrm{adm}}}{T_{\mathrm{direct}}}.
$$

In Stage 6, Clang branchless direct decoding runs at **$T_{\mathrm{direct}} = 108.22\;\text{ns/blk}$**. Even ignoring $c_{\mathrm{gate}}$ (which alone costs $+4.7\text{–}6.0\;\text{ns/blk}$ for buffer/lag indexing), real post-RoPE activations exhibit only $p_{\mathrm{hit}} \approx 0.55\%\text{–}1.80\%$ at $p_{\mathrm{adm}} = 1\%\text{–}20\%$, yielding gross decode savings of at most $0.60\text{–}1.95\;\text{ns/blk}$ (consistent with Stage 5's direct empirical measurement of `1.27 ns/blk [0.17, 2.28]` reuse saving at `1.50%` hit rate versus `+3.39 ns/blk [2.31, 4.27]` checking cost)—strictly smaller than $c_{\mathrm{gate}} + p_{\mathrm{adm}} c_{\mathrm{check}}$ across **every positive admission rate**.

## 4. Six-Stage Experimental Progression and Measured Results

Every stage captured unforced post-RoPE [10] keys from pinned `Qwen/Qwen2.5-0.5B` [8] (layers 5, 12, 20; both KV heads; 8 nonoverlapping 8D blocks per head = 48 streams per token) on strictly disjoint WikiText-2 [7] articles (**156 distinct titles, token hashes, and activation hashes** verified across Stages 1–6). Development calibration used the original 12 validation articles (`110,592` blocks) and was frozen before evaluating fresh held-out cohorts. Every timed output was verified bit-identical against an independent NumPy reference $E_8$ decoder, and speed ratios divide summed per-article medians with 10,000 paired article-bootstrap [9] draws.

### 4.1 Stages 1–5 Summary: Systematic Falsification of Lag, Hash, Angle, Joint, and Distance Selectors

| Stage & Suite | Held-Out Cohort (Blocks) | Best Candidate Selector | Certified Hit Rate (Oracle 32-tok Ceiling) | Speed vs. Direct [95% CI] | Speed vs. Own Closed Gate [95% CI] | Gate Outcome |
|---|---|---|---|---:|---:|---|
| **Stage 1 (`e8-echo`)** | 24×192 (`221,184`) | Learned lag (sphere / facet, NumPy) | 0.75% / 2.11% (**17.56%** oracle) | **0.74×** `[0.71, 0.77]` / **0.61×** `[0.58, 0.64]` | — | **KILLED** (70.8–84.9% fallback time) |
| **Stage 2 (`e8-selector32`)** | 24×192 (`221,184`) | 4-sign-bit 64-bucket C++ index + sphere | 1.648% (3,645 vs 3,575 lag-1; **17.84%** oracle) | **0.827×** `[0.820, 0.834]` (0/24 wins) | — (`0.885×` vs prev-tok; `0.145×` scan-32) | **KILLED** (loses 24/24 articles) |
| **Stage 3 (`e8-angle-gate`)** | 24×192 (`221,184`, 2 CPUs) | 2-coord prev-key cosine (5% target) | 0.10% (224 hits); 8-coord older-only `0.888×` random | CPU1 `1.038×` / CPU2 **`0.983×`** `[0.962, 1.004]` | **`0.986×`** `[0.975, 0.996]` (`0.980×` vs random) | **KILLED** (random & closed beat it) |
| **Stage 4 (`e8-older-candidate`)** | 24×192 (`221,184`, 2 CPUs) | Joint angle+mag $S(x,c)$ vs older cell | 1.29% (2,235 older-only vs 2,608 sq-dist) | CPU1 **`0.998×`** / CPU2 **`0.990×`** | **`0.979×`** / **`0.972×`** (random `1.075×`/`1.080×`) | **KILLED** (exposed GCC paradox) |
| **Stage 5 (`e8-distance-control`)** | 24×192 (`221,184`, 2 CPUs) | Same-binary sq-distance open vs closed | 1.50% (3,311 hits: 1,444 sphere + 1,867 facet) | `1.1221×` / `1.0474×` *(GCC artifact — see §4.2)* | **`0.9731×`** `[0.9687, 0.9773]` / **`0.9798×`** `[0.9767, 0.9829]` | **KILLED** (loses 24/24 open vs closed) |

Stage 5's supplemental four-way factorial on CPU 2 (`open/closed × copy/force-decode` in the same diagnostic binary) pinpointed the exact anomaly:
- Checking cost with direct decoding forced on both sides: **`+3.39 ns/blk [2.31, 4.27]`**.
- Apparent saving from switching on copying with gate open: `11.23 ns/blk [10.14, 12.79]`.
- **Switch effect with gate CLOSED and ZERO copies: `9.96 ns/blk [8.77, 11.24]`!**
- True reuse saving after subtracting the closed switch effect: **`1.27 ns/blk [0.17, 2.28]`** — strictly less than the `+3.39 ns/blk` checking cost (net cost **`+2.12 ns/blk [0.78, 2.98]`**).

### 4.2 Stage 6 Part 1: Machine-Level Assembly Forensics Solving the Closed-Loop Paradox

Why did a closed distance loop that executed *extra* work (lag lookup + 8D squared distance calculation + guaranteed fallback) beat a clean direct loop by `6%–15%` under GCC 13.3.0, and why did flipping an unused `reuse` boolean shift runtime by `+10–15 ns/blk` at zero admissions?

Inspecting the actual data distribution across the `221,184` held-out real key blocks revealed the root trigger: the $D_8$ integer-vs-half-integer coset comparison (`a <= b ? integer : halves` inside `nearest`) resolves true on **110,938 / 221,184 blocks (`50.16%`)** with an adjacent-block toggle rate of **`0.4971`**—the exact worst-case entropy for a dynamic hardware branch predictor. Disassembling the compiled binaries (`g++ 13.3.0` vs. `clang++ 18.1.3`, default and `-falign-functions=64 -falign-loops=64`, pinned Intel Xeon @ 2.20 GHz) exposed the exact machine instructions:

| Kernel Arm (`221,184` blocks) | GCC 13.3.0 ms (ns/blk) | GCC `a <= b` Codegen | GCC align64 (ms) | Clang 18.1.3 ms (ns/blk) | Clang `a <= b` Codegen |
|---|---:|:---:|---:|---:|:---:|
| `orig_direct` (`quantize_history`) | 28.160 (127.31) | `BRANCH (jnb)` | 27.417 | 24.136 (109.12) | `CMOV (cmovaeq)` |
| `direct_standalone` | 27.714 (125.30) | `BRANCH (jb)` | 27.277 | **23.936 (108.22)** | `CMOV (cmovaeq)` |
| `direct_matched_sig` | 28.179 (127.40) | `BRANCH (jb)` | 27.800 | 24.302 (109.87) | `CMOV (cmovaeq)` |
| `direct_with_dist_no_cert` | 29.235 (132.18) | `BRANCH (jb)` | 28.970 | 25.281 (114.30) | `CMOV (cmovaeq)` |
| `orig_closed` (`quantize_older`, `cut=-1`) | 26.500 (119.81) | `CMOV (cmovnb)` | 25.787 | 25.244 (114.13) | `CMOV (cmovaeq)` |
| `orig_open` (`quantize_older`, frozen) | 26.884 (121.55) | `CMOV (cmovnb)` | 26.579 | 25.614 (115.80) | `CMOV (cmovaeq)` |
| `direct_noinline_nearest` | **25.632 (115.89)** | `CMOV (cmovb)` | **25.075** | 24.739 (111.85) | `CMOV (cmovaeq)` |
| `closed_noinline_nearest` | 27.168 (122.83) | `CMOV (cmovb)` | 26.838 | 25.502 (115.30) | `CMOV (cmovaeq)` |

The paired speed ratios confirm total inversion once branchless codegen is equalized:
- **`orig_closed` vs. `direct_standalone`:** GCC default `1.0458× [1.0223, 1.0703]` (17/24 wins) $\longrightarrow$ **Clang default `0.9482× [0.9383, 0.9573]` (0/24 wins!)**.
- **`closed_noinline_nearest` vs. `direct_noinline_nearest` (forcing GCC to share one `CMOV` implementation):** **GCC default `0.9435× [0.9231, 0.9711]` (2/24 wins); GCC align64 `0.9343× [0.9232, 0.9444]` (0/24 wins!)**.
- **Resolution of the `+10–15 ns/blk` `closed_switch_effect`:** `objdump` disassembly of the compiled GCC binary proved that GCC loop-unswitched `if (reuse)` inside `probe_distance_variant` into two separate loops, emitting `vcomisd` + `jae`/`jb` (`BRANCH`) in the `reuse=0` copy and `vcomisd` + `cmovae` (`CMOV`) in the `reuse=1` copy! Under Clang 18.1.3, both unswitched copies emit `cmovae`, and `closed_switch_effect` collapses from `+10–13 ns/blk` to **`-0.57` to `+0.07 ns/blk`**.

### 4.3 Stage 6 Part 2: 12-Arm Williams-Square Sphere-vs-Facet and Early-Exit Pricing

On the same 24 articles (`221,184` blocks, `10,546` admitted at frozen 5% cutoffs), we crossed full 8D vs. early-exit distance accumulation with sphere-only (`distance < 0.5 - 1e-12`) vs. sphere+facet checks under both compilers:

| Arm (12-Arm Williams Square) | Certified Hits (Sphere + Facet) | GCC ms (ns/blk) | GCC vs. Own Closed [95% CI] | Clang ms (ns/blk) | Clang vs. Own Closed [95% CI] | Clang vs. `direct_matched` |
|---|---:|---:|---:|---:|---:|---:|
| `direct_matched` | 0 | 26.975 (121.96) | — | **24.041 (108.69)** | — | **1.0000×** |
| `sphere_full_open` | 1,444 (1,444 + 0) | 25.608 (115.78) | `0.9932× [0.9872, 0.9985]` (5/24) | 25.158 (113.74) | `0.9947× [0.9898, 0.9999]` (9/24) | `0.9556×` (0/24) |
| `facet_full_open` | 3,311 (1,444 + 1,867) | 26.067 (117.85) | `0.9811× [0.9694, 0.9919]` (2/24) | 25.364 (114.67) | `0.9846× [0.9798, 0.9900]` (1/24) | `0.9478×` (1/24) |
| `sphere_early_open` | 1,444 (1,444 + 0) | 29.261 (132.29) | `0.8248× [0.8180, 0.8322]` (0/24) | 29.338 (132.64) | `0.8295× [0.8251, 0.8340]` (0/24) | `0.8194×` (0/24) |
| `facet_early_open` | 3,311 (1,444 + 1,867) | 30.222 (136.64) | `0.8025× [0.7930, 0.8131]` (0/24) | 29.413 (132.98) | `0.8249× [0.8195, 0.8300]` (0/24) | `0.8173×` (0/24) |
| `sphere_all_early_open` | 1,472 (1,472 + 0) | 28.715 (129.83) | `0.8405×` (0/24) | 28.580 (129.21) | `0.8515×` (0/24) | `0.8412×` (0/24) |

Early-exit squared-distance summation was **13–15% slower than straight-line 8D summation on 24/24 articles** under both GCC (`0.8752×`/`0.8625×`) and Clang (`0.8575×`/`0.8623×`), inflating Clang checking cost from `+0.72` to **`+22.50 ns/blk`** (`sphere`) and `+4.55` to **`+24.43 ns/blk`** (`facet`) due to unpredictable per-coordinate exit branches. Sphere-only checks beat sphere+facet (`1.0179×` GCC, `1.0082×` Clang), yet surrendered 56.4% of hits (`1,867/3,311`) and still lost to both closed (`0.9932×`/`0.9947×`) and Clang branchless direct (`0.9556×`, 0/24 wins).

### 4.4 Stage 6 Part 3: Two-CPU `0%–20%` Admission Sweep on a Disjoint 24×512 Cohort (`589,824` Blocks)

To rule out the possibility that 5% admission was simply too high (or 192 tokens too short), we calibrated per-stream squared-distance quantiles across `{0%, 1%, 2%, 5%, 10%, 20%}` on the 12 validation articles (where **0% closed won overall** and `1%` was best positive at `0.9995×`, 68.8% precision) and evaluated a **brand-new disjoint 24×512-token cohort (`589,824` blocks, `12,288` tokens, excluding all 132 prior articles)** across two distinct cloud GPU/CPU CPUs (**AMD EPYC 7B12** and **Intel Xeon @ 2.20 GHz**):

| Target Rate (`T = 512`, `589,824` blks) | Certified Hits (Hit %, Sph + Fac) | CPU 1 EPYC ms (Mb/s) | CPU 1 vs. Closed [95% CI] (wins) | CPU 1 p95 Tail Ratio | CPU 2 Xeon ms (Mb/s) | CPU 2 vs. Closed [95% CI] (wins) | CPU 2 p95 Tail Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`0%` (closed)** | 0 (0.00%) | **45.397 (12.99)** | **1.0000×** | 1.0000× | **70.538 (8.36)** | **1.0000×** | 1.0000× |
| `1%` (best pos.) | 3,268 (0.55%, 2,303+965) | 45.812 (12.87) | `0.9909× [0.9587, 1.0229]` (12/24) | `0.8701×` | 70.668 (8.35) | `0.9982× [0.9939, 1.0029]` (9/24) | `0.9992×` |
| `2%` | 5,397 (0.92%, 3,016+2,381) | 46.863 (12.59) | `0.9687× [0.9380, 0.9999]` (5/24) | `0.9697×` | 71.202 (8.28) | `0.9907× [0.9862, 0.9952]` (6/24) | `0.9883×` |
| `5%` | 8,343 (1.41%, 3,618+4,725) | 47.614 (12.39) | `0.9534× [0.9216, 0.9874]` (3/24) | `1.0130×` | 72.152 (8.17) | `0.9776× [0.9727, 0.9824]` (0/24) | `0.9845×` |
| `10%` | 9,994 (1.69%, 3,687+6,307) | 48.833 (12.08) | `0.9296× [0.8999, 0.9597]` (4/24) | `0.9034×` | 74.130 (7.96) | `0.9515× [0.9446, 0.9589]` (0/24) | `0.9867×` |
| `20%` | 10,643 (1.80%, 3,687+6,956) | 52.178 (11.30) | `0.8700× [0.8422, 0.8983]` (1/24) | `0.9209×` | 78.610 (7.50) | `0.8973× [0.8905, 0.9042]` (0/24) | `0.9192×` |

Supplemental `T = 512` sweeps on Xeon confirmed the same verdict under `gcc sphere_full` (`1%`: `1.0004× [0.9963, 1.0045]`), `clang facet_full` (`1%`: `1.0007× [0.9965, 1.0049]`, **`0.9721×` vs. Clang direct `65.152 ms`**), and `clang sphere_full` (`1%`: `1.0096× [0.9988, 1.0233]`, **`0.9730×` vs. Clang direct `66.801 ms`**): across all primary and supplemental `T = 512` sweeps, **no positive admission rate achieved a 95% CI lower bound above `1.00×` over the closed loop**, and every positive rate remained strictly slower than branchless Clang direct decoding. Across all four-way switch controls at `T = 512`, `5%` admission incurred net overhead `+2.40 [+1.07, +3.58] ns/blk` (EPYC GCC), `+3.03 [+2.00, +4.11] ns/blk` (Xeon GCC), and `+1.65 [+0.73, +2.51] ns/blk` (Xeon Clang, with `closed_switch_effect = -0.57 ns/blk`). Shuffling the 512-token streams cut `5%` hits from `8,343` (`1.41%`) to `1,947` (`0.33%`), proving genuine temporal structure exists—yet remains far below the break-even threshold required to beat a 108 ns branchless direct $E_8$ decoder.

## 5. Limitations

1. **Scope of the kill:** This closeout governs **uncoupled 8D Euclidean $E_8$ CPU streaming quantization** on saved post-RoPE keys from `Qwen2.5-0.5B` (WikiText-2). It does **not** falsify reuse or amortization for **high-dimensional coupled metric decoding** (e.g., 32D–256D non-identity $M$ where direct Babai/Schur search costs hundreds of microseconds rather than 108 ns, as established in [cyclotomic-hexasphere-e8-root-repair](https://usaxsi.com/research/papers/cyclotomic-hexasphere-e8-root-repair/)).
2. **Hardware performance counters:** Managed Linux containers restricted `perf` (`perf_event_paranoid = 2`), so branch-misprediction verification rests on direct `objdump` disassembly (`vcomisd`+`jb` vs. `cmovaeq`), exact empirical 50.16% split measurement, `nearest_noinline` intervention, and cross-compiler Clang replication rather than hardware `branch-misses` PMU counts.
3. **Single model family / CPU focus:** Captures used `Qwen2.5-0.5B` FP16 activations timed in float64 on x86-64 CPUs. Because real hit rates are `< 2%` against a ~108 ns branchless direct decoder (and even lower relative cost on GPU SIMT/LUT paths, where our companion GPU KV lattice quantization study separately killed in-register Voronoi $E_8$ at 0.04×), scaling CPU $E_8$ reuse to larger models or GPU kernels failed its advancement gate.

## 6. Conclusion

Across **six consecutive evaluation stages**, **156 distinct WikiText-2 articles**, **589,824 disjoint eight-dimensional activation blocks (24 held-out 512-token articles × 48 eight-dimensional blocks per token)**, two CPU microarchitectures, and two compilers, **exact temporal codeword reuse for uncoupled 8D $E_8$ quantization on real LLM activations is cleanly and permanently closed**—with no positive admission rate's 95% CI lower bound exceeding `1.00×` over the closed loop and every tested rate losing to Clang branchless direct decoding. While real keys exhibit genuine temporal structure (17.56%–17.84% 32-token oracle ceiling; 4.3× drop under shuffling), practical causal selectors certify only 0.55%–2.11% of blocks, saving `< 2 ns/blk` against a `108 ns/blk` branchless direct Conway–Sloane decoder. Equally important, our assembly-level forensics resolved a deceptive `+6%–15%` apparent speedup under GCC 13.3.0 to an unpredictable 50.16% $D_8$ coset-branch artifact—demonstrating why cross-compiler (`Clang`) checks, same-binary closed-gate controls, and disassembly are mandatory whenever claiming sub-15% CPU kernel speedups.

## Availability

This manuscript (`manuscript.md`), its typeset PDF (`paper.pdf`), BibTeX citation record (`citation.bib`), and the structured quantitative summary tables (`results/RESULTS.md` and JSON summary) are openly archived under the Apache-2.0 License in the USAXSI Public Research repository (https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-12-01_lattice-paging-and-neutralization) and on the canonical USA Nexus Super Intelligence research portal (https://usaxsi.com/research/papers/e8-real-activation-cpu-reuse-closeout/). Internal exploratory runner scripts and historical intermediate working snapshots not required to inspect the reported specifications and summary metrics are omitted from this public archive.

## 8. Ethics

All activations were captured from the publicly released `Qwen/Qwen2.5-0.5B` checkpoint on the public WikiText-2 benchmark with zero proprietary or personal data. Publishing a thorough negative closeout—including an explicit retraction of an apparent `1.05×–1.15×` GCC speedup once assembly forensics exposed the `vcomisd`+`jb` vs. `cmov` artifact—prevents downstream engineers from adopting a slower, more complex quantizer under misleading single-compiler benchmarks.

## 9. References

1. Conway, J. H., & Sloane, N. J. A. (1982). Fast quantizing and decoding algorithms for lattice quantizers and codes. *IEEE Transactions on Information Theory, 28*(2), 227–232. <https://doi.org/10.1109/TIT.1982.1056484>
2. Conway, J. H., & Sloane, N. J. A. (1999). *Sphere Packings, Lattices and Groups* (3rd ed.). Springer-Verlag. <https://doi.org/10.1007/978-1-4757-6568-7>
3. Agrell, E., Eriksson, T., Vardy, A., & Zeger, K. (2002). Closest point search in lattices. *IEEE Transactions on Information Theory, 48*(8), 2201–2214. <https://doi.org/10.1109/TIT.2002.800499>
4. Mytkowicz, T., Diwan, A., Hauswirth, M., & Sweeney, P. F. (2009). Producing wrong data without doing anything obviously wrong! In *Proceedings of ASPLOS XIV* (pp. 265–276). <https://doi.org/10.1145/1508244.1508275>
5. Curtsinger, C., & Berger, E. D. (2013). STABILIZER: Statistically sound performance evaluation. In *Proceedings of ASPLOS XVIII* (pp. 219–228). <https://doi.org/10.1145/2451116.2451141>
6. Williams, E. J. (1949). Experimental designs balanced for the estimation of residual effects of treatments. *Australian Journal of Scientific Research, Series A, 2*(2), 149–168. <https://doi.org/10.1071/CH9490149>
7. Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2017). Pointer sentinel mixture models (WikiText-2). In *Proceedings of ICLR 2017*. <https://arxiv.org/abs/1609.07843>
8. Qwen Team. (2024). Qwen2.5 technical report. *arXiv preprint arXiv:2412.15115*. <https://arxiv.org/abs/2412.15115>
9. Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall/CRC. <https://doi.org/10.1201/9780429246593>
10. Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024). RoFormer: Enhanced transformer with rotary position embedding. *Neurocomputing, 568*, 127063. <https://arxiv.org/abs/2104.09864>
