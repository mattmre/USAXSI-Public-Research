# Invalidating Fragile Evaluation Scorecards and Quantifying Multi-Server Tool-Catalog Footprints: Three Adversarial Controls and Tokenizer Lower Bounds

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-04-26 & 2026-09-17 (`Cohort 2026-09-17`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-09-17_benchmark-and-catalog-falsifications`  
**Canonical Web Edition:** [https://usaxsi.com/research/papers/decision-benchmark-and-tool-catalog-falsifications/](https://usaxsi.com/research/papers/decision-benchmark-and-tool-catalog-falsifications/)  
**Source & Results Archive:** [https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-09-17_benchmark-and-catalog-falsifications](https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-09-17_benchmark-and-catalog-falsifications)

## Abstract

Technical due diligence on proposed AI architectures and multi-server agent runtimes frequently encounters benchmark scorecards that report green pass badges without negative controls, held-out splits, or non-axis-aligned perturbations. We report two empirical falsification and profiling audits from April and September 2026, accompanied by a standalone reproduction script (`code/verify_scorecard_controls.py`). First, when evaluating a proposed three-test validation scorecard for a non-autoregressive recurrent decision engine (`Python 3.11.9`, `PyTorch 2.5.1`), adding three elementary controls invalidated every test on the scorecard: (i) a holographic circular-convolution recurrence detector (`threshold = 0.88` over a 6-step cosine window) achieved its advertised **`0 / 200` (`0.0%`)** false-positive rate on random 5-step DAGs only because cumulative circular convolution orthogonalized repeated visits (\(\|H_t\|_2 \in [0.9903, 1.003]\)), firing **`0` alarms on explicit period-2 (`ABABAB`), period-3 (`ABCABC`), and period-5/6 loops** (`0.0%` recall); (ii) an in-sample \(1{,}024\)-dimensional linear/bilinear AND-coalition probe (\(2{,}048\) and \(3{,}072\) parameters fit to \(n = 2{,}000\) rows, base rate \(0.248\)) scored **`0.6445 / 0.6810`**—below the **`0.7520`** constant-negative classifier—achieved nearly identical **`0.6335 / 0.6560`** on **pure random labels** [1], and collapsed to **`0.5300 / 0.5530`** on a \(1{,}000/1{,}000\) train/test split (whereas a properly identified \(n = 20{,}000, d = 64\) held-out regime reached `0.7567 / 0.8340`); and (iii) a coordinate-pruning gate (`Prune_5% >= 0.95`) jumped from `0.3569` to **`1.0000`** only because synthetic \(\sigma = 12\) noise was planted on exactly \(50 / 1{,}024\) (\(4.88\%\)) axis-aligned coordinates—where an oracle-free noisy-variance sort also hit `1.0000`, \(\sigma = 1\) already passed at `0%` pruning (`0.9766`), and **dense rotated \(\sigma = 0.5\) noise flattened `0%`–`10%` pruning identically to `0.8945`**. Second, profiling a \(117\)-tool multi-server Model Context Protocol (MCP [2]) catalog (`36` native + `81` proxy tools, `21,429` bytes) with `cl100k_base` tokenization quantified exact static lower-bound footprints from **`4,531` tokens** (`legacy-full`) down to **`823`–`1,644` tokens** (`63.7%`–`81.8%` reduction) across workflow-scoped profiles while documenting why production JSON schemas scale \(3\text{--}5\times\) higher and why dynamic selector calls require strict cache-hit accounting.

---

## 1. Introduction: Auditing the Benchmark Before Buying the Architecture

In applied AI contracting and research review, teams are routinely presented with self-contained benchmark harnesses claiming that a novel architecture detects cyclic reasoning loops, extracts higher-order nonlinear feature coalitions, filters noisy embedding coordinates, or eliminates agent tool-context overhead. When the supplied test suite runs and prints `PASS`, reviewers rarely modify the test generator itself.

Yet an unvalidated benchmark can fail in two classic ways [1], [3], [4]:

1. **Trivial Specificity Without Sensitivity:** A detector tuned never to fire achieves `0.0%` false alarms on valid traces while missing `100%` of actual faults.
2. **Overparameterized Memorization & Axis-Aligned Planting:** Fitting \(p > n\) parameters in-sample without a random-label control [1] or planting sparse noise on the exact \(4.88\%\) of basis coordinates that a \(5\%\) coordinate pruner removes guarantees a synthetic victory that vanishes under orthogonal rotation \(Q \in \mathrm{O}(d)\) [5].

Section 2 details our September 17, 2026 three-control falsification of an externally proposed decision-engine test battery (reproducible via `code/verify_scorecard_controls.py`), and Section 3 presents our April 2026 `cl100k_base` MCP tool-catalog profile study alongside cache-aware token accounting rules.

---

## 2. Three Controls That Invalidated a Proposed Decision-Engine Scorecard

### 2.1 Control 1: Zero False Positives via Zero True Positives in Holographic Loop Detection

The first proposed harness claimed to detect reasoning cycles in a \(2{,}048\)-dimensional recurrent trajectory updated via orthogonal rotation \(R \in \mathrm{O}(2048)\) and circular FFT convolution \(H_t = \mathrm{ifft}(\mathrm{fft}(R H_{t-1}) \odot \mathrm{fft}(a_t))\), comparing \(\cos(H_t, H_{t-k}) > 0.88\) over a 6-step history window and advertising `0 / 200 = 0.0%` false alarms across random 5-step directed acyclic graphs (DAGs). Because cumulative circular convolution binds the *entire* non-repeating prefix history into \(H_t\) rather than isolating a fixed-lag state [6], visiting symbol `A` at step \(t = 3\) after `A-B-C-A` yields a vector nearly orthogonal to \(H_0 = A\) while state norms stay flat (`t=0: 1.000`, `t=1: 0.9974`, `t=2: 0.9903`, `t=3: 0.9946`, `t=4: 0.9992`, `t=5: 1.003`). Feeding explicit periodic loops (`k = 2` `ABABAB`, `k = 3` `ABCABC`, and multi-step `ABCDEABCDEAB`) into the exact detector raised **`0` alarms on every cyclic trace** (`0.0%` recall)! Detecting cycles requires state-identity hashing or windowed n-gram unbinding, never unbounded cumulative convolution.

### 2.2 Control 2: Random-Label Parity (`p > n`) in Linear/Bilinear Coalition Probes

The second harness claimed to prove higher-order coalition extraction on \(n = 2{,}000\) synthetic pairs \((x_1, x_2) \in \mathbb{R}^{1024} \times \mathbb{R}^{1024}\) with binary logical-AND target labels (positive base rate \(p_+ \approx 0.248\), so predicting all-zero achieves **`0.7520`** accuracy). Fitting a linear concatenation design matrix \(X_{\mathrm{lin}} \in \mathbb{R}^{2000 \times 2048}\) and a Hadamard-augmented bilinear matrix \(X_{\mathrm{bilin}} = [x_1,\, x_2,\, x_1 \odot x_2] \in \mathbb{R}^{2000 \times 3072}\) in-sample produced accuracies of `0.6445` and `0.6810`, from which the proposal inferred a `+3.65 pp` bilinear coalition advantage.

Notice the degrees-of-freedom defect: \(p_{\mathrm{lin}} = 2{,}048 > 2{,}000\) and \(p_{\mathrm{bilin}} = 3{,}072 \gg 2{,}000\)! Adding a Zhang et al. random-label permutation control [1] and an honest held-out split exposed pure overparameterization (Table 1):

| Coalition Probe Regime | Sample & Dimension (\(n,\, d\)) | Design Columns (\(p_{\mathrm{lin}} / p_{\mathrm{bilin}}\)) | Linear Accuracy | Bilinear Accuracy | Majority-Class Floor (\(1 - p_+\)) | Diagnostic Verdict |
|---|---|---|---|---:|---:|---|
| Proposed in-sample probe (real AND) | `n = 2,000, d = 1,024` (in-sample) | `2,048 / 3,072` (\(p > n\)) | `0.6445` | `0.6810` | `0.7520` | **Below trivial all-zero classifier** |
| **Control A: Exact same code, RANDOM labels** | `n = 2,000, d = 1,024` (in-sample) | `2,048 / 3,072` (\(p > n\)) | **`0.6335`** | **`0.6560`** | `0.7410` | **Memorizes pure noise** (\(3072 > 2048\) cols) |
| **Control B: Held-out split (real AND)** | `1,000` train / `1,000` test, `d = 1,024` | `2,048 / 3,072` | **`0.5300`** | **`0.5530`** | `0.7530` | **Collapses near coin-flip out-of-sample** |
| **Control C: Properly identified regime** | `10,000` train / `10,000` test, `d = 64` | `128 / 192` (\(n \gg p\)) | **`0.7567`** | **`0.8340`** | `0.7540` | **Genuine `+7.73 pp` held-out bilinear lift** |

### 2.3 Control 3: Orthogonal Basis Rotation Defeats Axis-Aligned Coordinate Pruning

The third harness injected Gaussian noise \(\mathcal{N}(0, \sigma^2)\) with \(\sigma = 12\) into exactly `50` fixed coordinates out of `1,024` (\(50 / 1024 = 4.883\%\)) and required mean cosine similarity to clean signal vectors to exceed `0.95` at `5%` coordinate pruning (`51` pruned dimensions). Because \(50 < 51\) and \(\sigma^2 = 144 \gg 1\), sorting coordinates by raw observed variance without any clean-signal oracle achieved the exact same `0.3569 -> 1.0000` jump! Table 2 shows what happens when \(\sigma = 1\) or when noise is rotated by an orthogonal matrix \(Q \in \mathrm{O}(1024)\) [5], [7]:

| Perturbation Geometry & Scale | Scoring Rule | Cosine @ `0%` Prune | Cosine @ `2%` Prune | Cosine @ `5%` Prune | Cosine @ `10%` Prune | Audit Finding |
|---|---|---:|---:|---:|---:|---|
| Planted axis-aligned (`50/1024` dims, \(\sigma = 12\)) | Oracle signal/noise ratio | `0.3569` | `0.4441` | `1.0000` | `1.0000` | Planted \(4.88\%\) spike removed by \(5\%\) cut |
| **Control A: Same axis-aligned (\(\sigma = 12\))** | **Oracle-free raw variance** | **`0.3569`** | **`0.4455`** | **`1.0000`** | **`1.0000`** | Trivial variance threshold ties oracle |
| **Control B: Signal-matched (\(\sigma = 1.0\))** | Oracle signal/noise ratio | **`0.9766`** | `0.9856` | `1.0000` | `1.0000` | Already passes `>= 0.95` gate at `0%` pruning |
| **Control C: Dense rotated basis (\(\sigma = 0.5\))** | Oracle signal/noise ratio | **`0.8945`** | **`0.8945`** | **`0.8945`** | **`0.8946`** | **Basis-dependent coordinate pruning fails completely** |

---

## 3. Workflow-Scoped MCP Tool-Catalog Token Lower Bounds

In multi-server Model Context Protocol (MCP [2]) deployments aggregating native orchestration tools with child servers (filesystem, version control, speech, database), sending the complete `tools/list` schema on every session turn consumes substantial prompt capacity [8], [9]. Using the exact `cl100k_base` BPE tokenizer [10], we benchmarked static `tools/list` serialization across five workflow-scoped profiles over a 117-tool synthetic catalog (`36` native + `81` proxy tools) while enforcing reachability of `7` mandatory governance skills via lazy workflow resolution (Table 3).

| Discovery Profile | Always-Visible Tools | Serialized Payload Bytes | Exact `cl100k_base` Tokens | Reduction vs. `legacy-full` (`117` tools) | Intended Session Scope |
|---|---:|---:|---:|---:|---|
| `voice` | `20` | `3,737 B` | **`823`** | **`-81.84%`** | Low-latency audio/voice sidecar sessions |
| `research` | `27` | `4,919 B` | **`1,011`** | **`-77.69%`** | Read-only repository & evidence exploration |
| `default` / `legacy-dynamic` | `36` | `6,388 B` | **`1,318`** | **`-70.91%`** | Native core visible; child proxies on-demand |
| `coding` | `44` | `7,982 B` | **`1,644`** | **`-63.72%`** | Full file-edit, Git, PR, and skill execution |
| `legacy-full` (unscoped baseline) | `117` | `21,429 B` | **`4,531`** | `0.00%` | Every native & proxy schema sent upfront |

### Critical Accounting Boundaries for Tool & Context Pilots

1. **Synthetic Lower Bound vs. Production Verbosity:** Because the synthetic benchmark uses terse one-line descriptions, the figures in Table 3 represent **strict lower bounds** (`4,531` tokens); verbose production JSON schemas with nested parameter enums typically consume \(3\text{--}5\times\) more tokens (`~12K–31K`), while preserving the strict monotonic ordering `voice < research < default < coding < legacy-full`.
2. **Static Profile Filtering Beats Model-Invoked Selector Turns on Short Horizons:** Static deterministic profile scoping eliminates `63.7%–81.8%` of catalog tokens at **zero extra inference latency** and **zero prefix-cache invalidation** [9]. By contrast, dynamically invoking an auxiliary LLM selector turn or mutating mid-session system prompts can consume tens of thousands of selector tokens and invalidate KV prefix-cache hits—requiring any dynamic context-injection pilot to track **uncached input tokens + selector overhead**, never raw single-turn prompt bytes alone.

---

## References

[1] C. Zhang, S. Bengio, M. Hardt, B. Recht, and O. Vinyals, "Understanding deep learning (still) requires rethinking generalization," *Commun. ACM*, vol. 64, no. 3, pp. 107–115, 2021.

[2] Anthropic, *Model Context Protocol (MCP) Specification*, Open Protocol Standard, 2024.

[3] T. Niven and H.-Y. Kao, "Probing neural network comprehension of natural language arguments," in *Proc. ACL*, 2019, pp. 4658–4664.

[4] S. Gururangan et al., "Annotation artifacts in natural language inference data," in *Proc. NAACL-HLT*, 2018, pp. 107–112.

[5] G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed. Johns Hopkins University Press, 2013.

[6] J. L. Ba, J. R. Kiros, and G. E. Hinton, "Layer normalization," *arXiv preprint arXiv:1607.06450*, 2016.

[7] D. L. Donoho and I. M. Johnstone, "Ideal spatial adaptation by wavelet shrinkage," *Biometrika*, vol. 81, no. 3, pp. 425–455, 1994.

[8] T. Schick et al., "Toolformer: Language models can teach themselves to use tools," in *Proc. NeurIPS*, 2023.

[9] W. Kwon et al., "Efficient memory management for large language model serving with PagedAttention," in *Proc. ACM SOSP*, 2023, pp. 611–626.

[10] OpenAI, *tiktoken: Fast BPE Tokeniser for Use with Models (`cl100k_base`)*, Open-Source Software Library, 2023.
