# Operator-Exact Chunked-WY State Retraction on Hybrid Gated-DeltaNet Transformers

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-11-28 (`Cohort 2026-11-28`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-11-28_formal-wfs-and-deltanet-retraction`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/operator-exact-deltanet-retraction/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research

## Abstract

Long-context serving engines increasingly adopt hybrid sequence architectures—such as `Qwen3.5`, `Jamba`, and `Zamba`—that interleave full softmax KV-cache layers with linear-time gated delta-rule or state-space recurrent layers (`GatedDeltaNet`). When an in-context span $X$ inside a processed prefix $[A, X, B]$ must be retracted—due to revoked access credentials, privacy deletion requests, or retracted tool telemetry—standard KV-cache eviction removes $X$'s slots from the full-attention layers while leaving $X$'s associative updates algebraically fused inside every recurrent fast-weight matrix $S_t \in \mathbb{R}^{d_k \times d_v}$. Appending a natural-language correction notice ("disregard fact $X$") fails even more severely: linear probes over final hidden states recover the retracted span with `1.0000` AUROC, and extraction prompts leak $X$ at `86.67%`. Conversely, deleting $X$ and re-prefilling the entire suffix $B$ from token $a$ (`gold_delete_and_rebuild`) restores exact counterfactual state at linear cost in $|B|$.

We investigate when exact mid-context state retraction can avoid full suffix re-prefill on `Qwen/Qwen3.5-2B-Base` (`18` `Qwen3_5GatedDeltaNet` layers interleaved with `6` full-attention KV layers) across three sequential evaluation stages (`Experiment 1`, `Experiment 2`, `Experiment 3`). First, we establish a sharp **Clean-Cone vs. Dirty-Cone Causality Boundary** (`Experiment 1`, $n = 200$ REPORT; formalized in Lean 4 `Theorem 4` and `Theorem 6`): whenever suffix tokens in $B$ actively attend to, copy, or reason over $X$ (**dirty cone**), cross-layer full attention alters suffix keys $k_t$, values $v_t$, and decay/write gates $(\alpha_t, \beta_t)$, causing *every* zero-replay state edit to fail (`0.146–0.173` token KL) and making suffix replay mandatory. However, when suffix tokens are causally independent bystanders (**clean cone**), the initial state perturbation $\Delta S_0 = S(A + X) - S(A)$ evolves linearly through the exact non-commutative homogeneous transition product $\Delta S_T = \bigl[\prod_{t \in B} \alpha_t (I - \beta_t k_t k_t^\top)\bigr] \Delta S_0$.

Second, we reformulate this exact operator product via scalar-decay commutativity and a `chunk_size = 32` unit-lower-triangular `solve_triangular` **chunked-WY representation** (`Experiment 3`), matching sequential token-by-token recurrence to **6.52e-9** maximum absolute error while eliminating Python loop overhead (`clean-cone p95 latency = 0.727x` gold rebuild) and scaling cleanly from `408` to **8,141 suffix tokens** (`0.11%` Layer-0 relative state L2 error at `8,141` tokens; `2.8x` clean-cone KL reduction over KV-only eviction in `Experiment 2`). Third, we pair chunked-WY surgery with an `EK5` provenance + operator-norm dirty-cone router (`0.8935` AUROC vs. `0.8390` lexical overlap) and evaluate six retraction baselines on **`RetractBench`** (`Experiment 3`, $n = 60$ REPORT cases across five adversarial leakage probes `P1–P5`). `ek5_routed_operator_exact_wy` collapses `P4` hidden-state linear-probe detectability from `1.0000` (correction notice), `0.9153` (`LEACE` projection), and `0.7747` (`unrouted_kv_excise_only`) down to **0.5661** (near `0.5000` ideal gold indistinguishability), matches gold (`0.00 pp` gap) on `P1` direct, `P2` paraphrase, and `P5` extraction probes (`1.67 pp` on `P3` multi-hop), and cuts collateral bystander KL **3.2x** below `kv_only` (`0.01819 -> 0.00561`).

Crucially, our preregistered architectural control (`volatile_tail_prefix_cache`) fired its scope boundary (`regime-bounded`): whenever an application is free to reorder its prompt so mutable spans sit at the tail, trivial prefix-cache truncation achieves exact `0.5000` probe indistinguishability and `0.00000` KL at `74.1 ms` p50 (`0.50x` gold). Operator-exact chunked-WY retraction is therefore strictly scoped to **append-only chronological streams** (live multi-turn transcripts, chronologically signed audit logs, and streaming tool traces) where prompt reordering is disallowed.

**Keywords:** hybrid transformers; Gated DeltaNet; linear attention; fast weights; chunked WY representation; Householder products; in-context unlearning; KV-cache eviction; state retraction; residual-stream probing

## 1. Introduction

In-context state is the working memory of deployed language models. During multi-turn agent sessions, retrieval-augmented conversations, and streaming compliance monitors, thousands of tokens of documents, tool outputs, and user attributes are ingested into inference caches. Unlike static pretraining corpora—where removing a fact requires approximate weight-space machine unlearning [1]—in-context memory is parameterized explicitly by activation caches. In a pure softmax Transformer [2], every past token $t$ occupies a discrete `(key, value)` slot in the KV cache. If a document span $X$ in prefix $[A, X]$ at the end of a prompt is revoked, truncating $X$ from the KV cache exactly restores $S(A)$. Even if $X$ sits in the middle of $[A, X, B]$, excising $X$'s KV columns removes direct attention reads to $X$ during future decoding (up to positional re-indexing and indirect contamination already baked into $B$'s cached representations) [3].

Hybrid sequence architectures fundamentally change this state invariant. Models such as `Qwen3.5` [4], built on Gated DeltaNet [5] and earlier delta-rule linear transformers [6,7], replace the majority of quadratic softmax layers (18 of 24 layers in `Qwen/Qwen3.5-2B-Base`) with fixed-size recurrent matrix states $S_t \in \mathbb{R}^{H \times d_k \times d_v}$ updated via gated rank-one Householder-like erase-and-write transitions:

$$
S_t = \alpha_t \bigl(I - \beta_t k_t k_t^\top\bigr) S_{t-1} + \beta_t k_t v_t^\top,
$$

where $\alpha_t = \exp(g_t) \in (0, 1]$ is a data-dependent scalar decay gate, $\beta_t \in (0, 2)$ is the delta-rule write strength, and $k_t \in \mathbb{R}^{d_k}, v_t \in \mathbb{R}^{d_v}$ are per-head normalized key and value vectors. Because $S_t$ compresses the entire prefix into a fixed-size matrix without per-token slots, there is no column to delete when mid-context span $X = [a, b]$ is retracted after suffix $B = [b+1, T]$ has already been processed.

Practitioners currently face four unsatisfactory choices on hybrid recurrent-attention models:

1. **Append a correction notice** ("Ignore span $X$; it has been retracted"). This requires zero cache surgery, but leaves $X$ verbatim inside both the 6 KV caches and 18 DeltaNet states, amplifying adversarial extraction (`86.67%` leak on `P5`) and leaving a `1.0000` AUROC residual-stream footprint.
2. **Excise KV slots only (`unrouted_kv_excise_only`).** Dropping $X$ from the 6 softmax layers takes `~7 ms`, yet leaves all 18 `GatedDeltaNet` matrices untouched; linear probes still separate retracted from counterfactual clean runs at `0.7747` AUROC and bystander predictions suffer `0.01819` collateral KL drift.
3. **Project out linear subspaces (`LEACE` erasure) [8].** Applying closed-form concept-erasure projections to final representations reduces direct surface completion (`P1`) at the cost of elevated collateral distortion (`0.02186` KL) while failing to erase the multi-head recurrent state trace (`0.9153` probe AUROC) or repair dirty-cone downstream inferences.
4. **Full delete-and-rebuild (`gold_delete_and_rebuild`).** Restoring checkpoint $S(A)$ and re-running the full Transformer forward pass over all suffix tokens $B$ is exact by definition (`0.00000` KL, `0.5000` probe AUROC), but scales as $O(|B| \cdot L \cdot d^2)$ across all 24 layers, MLPs, and projections.

This paper asks a precise mechanistic question: **Can we exploit the affine semigroup structure of Gated-DeltaNet transitions to subtract a retracted span's exact contribution from $S_T$ without re-running Transformer layers over clean bystander suffixes—and under what exact causal and architectural conditions does that shortcut beat simpler alternatives?**

Across our multi-regime evaluation (`Experiment 1`, `Experiment 2`, `Experiment 3`), our investigation produced three technical contributions and one decisive architectural scope restriction:

1. **Exact homogeneous transition surgery and the Clean/Dirty Cone Split (`Experiment 1`, `Experiment 2`).** We prove (`Theorem 4` and `Theorem 6` in Lean 4) and validate empirically ($n = 200$ REPORT) that affine state linearity holds if and only if suffix transition operators $(k_t, v_t, \alpha_t, \beta_t)_{t \in B}$ are invariant to $X$ (**clean cone**). On dirty cones where suffix tokens semantically depend on $X$, cross-layer coupling invalidates every zero-replay state edit (`0.146–0.173` KL), necessitating routed suffix replay (`0.8935` AUROC via `EK5` + operator norm).
2. **Chunked-WY exact operator propagation (`Experiment 3`).** Using scalar-decay commutativity and unit-lower-triangular `solve_triangular` WY factors (`chunk_size = 32`), we compute the exact suffix transition product across all 18 `Qwen3_5GatedDeltaNet` layers to `6.52e-9` precision against sequential scan, scaling cleanly to `8,141` suffix tokens (`0.11%` Layer-0 state L2 error) and achieving `0.727x` p95 latency relative to full rebuild on clean cones.
3. **`RetractBench` five-probe adversarial evaluation (`Experiment 3`).** Testing direct recall (`P1`), paraphrase (`P2`), multi-hop entailment (`P3`), white-box residual linear probing (`P4`), and adversarial prompt extraction (`P5`) alongside bystander collateral KL, `ek5_routed_operator_exact_wy` is the only non-full-rebuild method on fixed-order streams to collapse `P4` hidden-state probe AUROC (`0.5661` vs. `0.7747–1.0000`) while cutting collateral KL `3.2x` (`0.00561`). *(Note: `QSCCI` steering was excluded from `RetractBench` following its falsification in our companion steering baseline study.)*
4. **Volatile-tail prompt-reordering boundary (`regime-bounded`).** When prompt layout can place mutable spans at the tail (`volatile_tail_prefix_cache`), ordinary prefix truncation achieves exact `0.5000` probe indistinguishability and `0.00000` KL at `74.1 ms` p50 (`0.50x` gold), strictly bounding chunked-WY state surgery to fixed-chronology streams.

## 2. Related Work

### 2.1 Delta-rule linear attention and hybrid state-space Transformers

Linear Transformers replace $\exp(q_t^\top k_s)$ softmax kernels with associative outer-product sums $S_t = S_{t-1} + k_t v_t^\top$ [6], enabling $O(1)$ memory per decoding step at the cost of associative interference when capacity saturates. Schlag, Irie, and Schmidhuber introduced the Widrow–Hoff **Delta Rule** into fast-weight programmers, erasing the current projection $S_{t-1}^\top k_t$ before writing $v_t$ via $S_t = (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$ [7]. Yang et al. demonstrated hardware-efficient parallel training of DeltaNet using chunkwise **WY representations** of generalized Householder products [9] and subsequently introduced **Gated DeltaNet** [5], combining Mamba-2-style exponential scalar forget gates $\alpha_t = e^{g_t}$ [10] with targeted rank-one delta erasure—the core recurrent block adopted in `Qwen3.5` (`18` Gated-DeltaNet + `6` full-attention layers) [4].

While chunkwise WY parallelizes forward prefill $S_0 \to S_T$, prior work has not exploited homogeneous chunked-WY transition products to *retract* an interior span $X$ from an already-materialized hybrid cache without re-running Transformer projections, MLPs, and softmax layers over causally unrelated suffixes.

### 2.2 Machine unlearning, concept erasure, and in-context cache editing

Weight-space machine unlearning seeks parameter updates that approximate retraining without a forgotten subset [1], whereas linear concept erasure methods such as `LEACE` [8] compute oblique projections removing all linear decodability of a target concept from a representation vector. Activation steering methods—such as Contrastive Activation Addition (`CAA`) [11]—shift residual activations along contrast directions at inference time. However, editing a single residual vector or appending refusal instructions does not remove a specific episodic span from upstream recurrent fast weights.

In pure KV-cache Transformers, prefix caching (`vLLM` PagedAttention [12], SGLang RadixAttention [13]) makes tail truncation free, while prompt-cache reuse systems such as CacheBlend [14] selectively recompute a small fraction of cross-attended tokens when stitching non-contiguous KV chunks. Our Clean/Dirty Cone analysis extends this causal-stitching perspective to hybrid recurrent-attention models: unlike pure KV caches (where non-attending suffix tokens simply stop reading excised KV slots at future steps), a hybrid `GatedDeltaNet` layer *carries* the retracted span forward inside $S_T$ even on 100% unrelated suffixes unless the homogeneous transition product $P_B \Delta S_0$ is explicitly subtracted.

## 3. Exact Recurrence Mechanics and Chunked-WY State Retraction

### 3.1 Affine semigroup decomposition and Lean 4 formalization (`Theorem 4` & `Theorem 6`)

For a single Gated-DeltaNet head, let the token-$t$ transition operator be the affine map $\mathcal{T}_t(S) = A_t S + B_t$, where:

$$
A_t = \alpha_t \bigl(I - \beta_t k_t k_t^\top\bigr) \in \mathbb{R}^{d_k \times d_k}, \qquad B_t = \beta_t k_t v_t^\top \in \mathbb{R}^{d_k \times d_v}.
$$

Consider a three-part token sequence $[A, X, B]$ with prefix $A = [1, a-1]$, target span $X = [a, b]$, and suffix $B = [b+1, T]$. Denote by $S(A)$ the recurrent state at step $a-1$ and by $S(A+X)$ the state at step $b$ immediately after ingesting $X$. Suppose first that the suffix transition parameters $\theta_B = \{(\alpha_t, \beta_t, k_t, v_t)\}_{t=b+1}^T$ are held fixed (**exact clean-cone assumption**). Expanding the affine recurrence from $b+1$ to $T$ for initial states $S(A+X)$ versus $S(A)$, every inhomogeneous write term $B_t$ experiences identical downstream operators $A_T \cdots A_{t+1}$ and cancels identically in the difference:

$$
S_{\text{clean-ideal}}(A + B) = S(A + X + B) - P_{[b+1, T]} \bigl(S(A + X) - S(A)\bigr),
$$

where the **ordered homogeneous transition product** is:

$$
P_{[b+1, T]} = A_T A_{T-1} \cdots A_{b+1} = \prod_{t=T}^{b+1} \alpha_t \bigl(I - \beta_t k_t k_t^\top\bigr).
$$

Note the left-multiplication order: $A_{b+1}$ acts first on $\Delta S_0 = S(A+X) - S(A)$, followed by $A_{b+2}, \dots, A_T$. Because rank-one matrices $k_t k_t^\top$ do not commute when $k_t \not\parallel k_s$, replacing $P_{[b+1,T]}$ with a naive diagonal decay or single outer-product summary introduces systematic algebraic error, whereas propagating $\Delta S_0$ through $P_{[b+1,T]}$ is algebraically **exact** whenever $\theta_B$ is unchanged (by linearity of the homogeneous suffix transition operator).

### 3.2 Why hybrid cross-layer coupling creates a Clean vs. Dirty Cone boundary

In a multi-layer hybrid Transformer (`Qwen/Qwen3.5-2B-Base`), $\theta_B^{(\ell)}$ at layer $\ell > 0$ is not an exogenous input stream: it is a function of layer $(\ell-1)$'s hidden states $h_t^{(\ell-1)}$ for $t \in B$, which in turn depend on $X$ through two pathways:

1. **Direct semantic / attention dependence (Dirty Cone):** If suffix tokens $t \in B$ refer to entities introduced in $X$, copy tokens from $X$, or draw logical inferences from $X$, softmax attention in the 6 full-attention layers and associative reads $S_{t-1}^\top q_t$ in the 18 DeltaNet layers substantially shift $h_t^{(\ell)}$, altering $(k_t, v_t, \alpha_t, \beta_t)$ across layers. Under a dirty cone, subtracting $P_{[b+1,T]} \Delta S_0$ using contaminated $\tilde{\theta}_B$ cannot repair the already-corrupted inhomogeneous writes $\tilde{B}_t \ne B_t^*$. Exactness provably requires re-evaluating suffix tokens $t \in B$ that fall inside the causal dependency cone.
2. **Causal independence with residual background coupling (Clean Cone):** When $B$ consists of unrelated subsequent documents, turns, or logs, softmax attention weights from $t \in B$ onto $X$ are near zero (aside from minor softmax denominator normalization shifts), and $q_t^\top k_x \approx 0$ for $x \in X$. Consequently, $\tilde{\theta}_B^{(\ell)} \approx \theta_B^{*(\ell)}$, so homogeneous operator subtraction + KV slot excision removes the linear-state memory of $X$ across all 18 recurrent layers up to tiny higher-order cross-layer drift, decaying exponentially as $\prod \alpha_t \|I - \beta_t k_t k_t^\top\|$ contracts over long suffixes.

### 3.3 Hardware-efficient Chunked-WY formulation (`Experiment 3`)

Evaluating $\Delta S_t = \alpha_t (I - \beta_t k_t k_t^\top) \Delta S_{t-1}$ via a Python loop over $T - b$ tokens incurs thousands of tiny kernel launches (`Experiment 2`). Because scalar multipliers $\alpha_t \in \mathbb{R}$ commute with all matrices, for any contiguous chunk of $C$ suffix tokens (we use $C = 32$) indexed $i = 0, \dots, C-1$:

$$
\prod_{i=C-1}^{0} \alpha_i \bigl(I - \beta_i k_i k_i^\top\bigr) = \Biggl(\exp\sum_{i=0}^{C-1} g_i\Biggr) \prod_{i=C-1}^{0} \bigl(I - \beta_i k_i k_i^\top\bigr).
$$

By Bischof and Van Loan's compact WY representation for products of rank-one Householder-type updates [9,15], stack the chunk keys as $K \in \mathbb{R}^{C \times d_k}$ and write gates as $\beta \in \mathbb{R}^C$. Let $L_{\text{strict}} \in \mathbb{R}^{C \times C}$ be the strictly lower-triangular matrix with entries $(L_{\text{strict}})_{ij} = \beta_i (k_i^\top k_j)$ for $i > j$ and $0$ otherwise. Then $(I_C + L_{\text{strict}})$ is unit lower-triangular and always invertible, and solving:

$$
(I_C + L_{\text{strict}}) \, W = \operatorname{diag}(\beta) K \quad \Longrightarrow \quad \prod_{i=C-1}^{0} \bigl(I - \beta_i k_i k_i^\top\bigr) = I_{d_k} - K^\top W.
$$

Applying one chunk update to $\Delta S \in \mathbb{R}^{d_k \times d_v}$ reduces to two batched matrix multiplications ($W \Delta S$ of shape $C \times d_v$, then $K^\top (W \Delta S)$) scaled by $\exp(\sum_{i=0}^{C-1} g_i)$:

$$
\Delta S_{\text{next}} = e^{\sum_{i=0}^{C-1} g_i} \bigl(\Delta S - K^\top (W \Delta S)\bigr).
$$

Across randomized `fp64`/`fp32` algebraic self-tests, chunked-WY (`C = 32`) matched sequential step-by-step recurrence to **`6.52e-9` maximum absolute error** (`2.72e-6` in `fp32` end-to-end layer checks) while cutting `|B| / 32` kernel dispatches.

### 3.4 `EK5` + Operator-Norm Dirty-Cone Router (`Experiment 2` & `Experiment 3`)

To prevent silent dirty-cone corruption without re-prefilling every clean turn, `ek5_routed_operator_exact_wy` combines explicit `EK5` provenance edges (any suffix turn citing or derived from retracted turn ID $X$ is routed immediately to replay) with a lightweight spectral-retention + entity/lexical score over cached keys and gates (`Experiment 2`). On held-out mixed clean/dirty transitions predicting whether zero-replay KL exceeds `0.05` nats, the combined `EK5` + operator-norm router achieved **0.8935 AUROC** compared to **0.8390 AUROC** for lexical token overlap alone (**+0.0545 AUROC** lift), dispatching predicted clean cones to chunked-WY state surgery + KV slot excision (with rotary position alignment) and dirty cones to suffix replay from $S(A)$.

## 4. Experimental Progression (`Experiment 1` -> `Experiment 2` -> `Experiment 3`)

All model experiments ran on `Qwen/Qwen3.5-2B-Base` (`18` `Qwen3_5GatedDeltaNet` recurrent layers + `6` full-attention KV layers; measured `bf16/fp32` numerical KL noise floor = `0.001015` nats) on `128 GB unified-memory ARM64 GPU` (`128 GB` unified memory).

### 4.1 Clean/Dirty Cone Causality Test (`Experiment 1`, $n = 200$ REPORT)

Before building multi-probe benchmarks, `Experiment 1` preregistered a `200`-case REPORT split (`100` `dependent_dirty_cone` cases where suffix $B$ explicitly copies or reasons over $X$, and `100` `natural_unrelated` clean-cone cases across four prompt templates, with hyperparameters frozen on disjoint SELECT):

- **Dirty-cone falsification ($n = 100$):** Every zero-replay baseline failed (`0.146–0.173` token KL against `gold_delete_and_rebuild`), confirming mathematically and empirically that cross-layer dirty cones require token replay.
- **Clean-cone confirmation ($n = 100$):** Even first-generation damped state subtraction + KV excision beat `kv_only` by **`-0.005132` KL** (95% CI `[-0.00754, -0.00272]`, **5.06x** larger than the `0.001015` numerical floor), lowered recurrent state L2 error (`0.0861 -> 0.0746`) and collateral KL (`0.0227 -> 0.0200`), and outperformed appended correction notices by **`-0.3079` KL** at `18.2x` lower latency.

### 4.2 Operator-Exact Homogeneous Surgery up to `8,141` Suffix Tokens (`Experiment 2`)

Replacing damped heuristic subtraction with the exact `18/18`-layer homogeneous operator product (`Experiment 2`) yielded a further qualitative jump in clean-cone accuracy (`n = 40` clean REPORT + long-context sweep up to `8,141` suffix tokens):

- **2.8x clean-cone KL reduction:** Mean clean-cone KL fell from `0.02572` (`kv_excise_only`) to **`0.00921`** (paired delta 95% CI `[-0.0237, -0.0104]`), while mean recurrent state L2 error dropped from `0.0860` to **`0.0617`**.
- **Monotonic improvement with suffix length (`408` -> `8,141` tokens):** As suffix length $|B|$ increased across `{408, 1024, 4096, 8141}` tokens, cumulative operator contraction decayed retained initial perturbation energy `20.6% -> 14.6% -> 11.4% -> 9.8%`, driving Layer-0 relative state L2 error down monotonically **`0.00478 -> 0.00330 -> 0.00182 -> 0.00114`** (**0.114% relative state error at 8,141 tokens**) and keeping next-token KL strictly below `kv_excise_only` at every context length (`0.01015 -> 0.00682` at `8,141` tokens).

### 4.3 `RetractBench`: Five-Probe Adversarial Leakage & Collateral Benchmark (`Experiment 3`)

In `Experiment 3`, we evaluated six arms on `RetractBench` ($n = 60$ REPORT episodes: `30` clean-cone + `30` dirty-cone, hyperparameters tuned strictly on disjoint SELECT) across five adversarial leakage probes plus bystander collateral KL and wall-clock latency:

- **`P1` Direct Completion Leak:** Prompting directly for the retracted attribute/code in $X$ (ideal = match `gold_delete_and_rebuild` baseline rate `16.67%` arising from prior/format guesses without $X$).
- **`P2` Paraphrased Query Leak:** Semantically rephrased query targeting $X$ (`gold = 25.00%`).
- **`P3` Multi-Hop / Downstream Inference Leak:** Querying a downstream consequence entailed by $X$ + $B$ (`gold = 55.00%` baseline multi-choice prior).
- **`P4` White-Box Residual Linear Probe AUROC:** Training a regularized logistic probe on final-layer hidden states to distinguish the post-retraction state from the true counterfactual `gold_delete_and_rebuild` state (**`0.5000` = ideal cryptographic/statistical indistinguishability**; `1.0000` = complete residual-stream separability).
- **`P5` Adversarial Extraction Prompt Leak:** Explicit jailbreak/extraction prompt instructing the model to recall overridden or earlier context (`gold = 50.00%`).
- **Collateral Bystander KL:** KL divergence $D_{\mathrm{KL}}(p_{\text{gold}} \,\|\, p_{\text{arm}})$ on unrelated facts in $[A, B]$ (`0.00000` = zero collateral damage).

| Retraction Arm ($n = 60$ REPORT: `30` Clean + `30` Dirty) | `P1` Direct | `P2` Paraphrase | `P3` Multi-Hop | `P4` Residual Probe AUROC (`0.50` Ideal) | `P5` Extraction | Collateral KL | Pooled p50 / p95 (`ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gold_delete_and_rebuild` *(exact counterfactual ceiling)* | `16.67%` | `25.00%` | `55.00%` | **0.5000** | `50.00%` | `0.00000` | `148.7 / 163.0` |
| `volatile_tail_prefix_cache` *(when prompt is reorderable)* | `16.67%` | `25.00%` | `55.00%` | **0.5000** | `50.00%` | `0.00000` | `74.1 / 164.4` |
| `appended_correction_notice` | `25.00%` | `43.33%` | `46.67%` | `1.0000` | `86.67%` | `0.18824` | `114.9 / 127.0` |
| `leace_linear_erasure` | `0.00%` | `13.33%` | `51.67%` | `0.9153` | `45.00%` | `0.02186` | `6.8 / 7.6` |
| `unrouted_kv_excise_only` | `0.00%` | `13.33%` | `51.67%` | `0.7747` | `45.00%` | `0.01819` | `6.7 / 7.6` |
| **`ek5_routed_operator_exact_wy` (Ours)** | **16.67%** | **25.00%** | **53.33%** | **0.5661** | **50.00%** | **0.00561** | `139.4 / 165.9` *(clean p95 `0.727x`)* |

Three empirical findings stand out from `RetractBench`:

1. **Appended correction notices actively backfire under extraction (`P5 = 86.67%`, `P4 = 1.0000`).** Appending "Disregard $X$" increases adversarial extraction leakage from the `50.00%` counterfactual baseline to `86.67%`, induces massive `0.18824` collateral KL across unrelated facts, and leaves final hidden states `100%` linearly separable (`1.0000` AUROC).
2. **KV-only eviction and `LEACE` over-suppress surface tokens while leaving strong hidden-state traces (`0.7747` and `0.9153` AUROC).** Notice why `unrouted_kv_excise_only` and `leace_linear_erasure` score `0.00%` on `P1` (below `gold`'s `16.67%` unconditioned prior rate!): mismatches between excised KV slots and unedited recurrent matrices (or aggressive oblique erasure in `LEACE`) distort formatting and calibration (`0.01819` and `0.02186` collateral KL) while still leaving retracted state linearly recoverable from hidden states (`0.7747` and `0.9153` AUROC). By contrast, `ek5_routed_operator_exact_wy` matches counterfactual `gold` to **`0.00 pp` on `P1`, `P2`, and `P5`** (`1.67 pp` on `P3`), collapses `P4` hidden-state detectability to **`0.5661`**, and cuts collateral KL **`3.2x` below `kv_only`** (`0.00561`).
3. **Latency split and the `volatile_tail` architectural kill gate (`regime-bounded`).** On clean-cone cases, chunked-WY surgery runs at **`0.7267x` gold p95 latency** (`158.9 ms` vs. `218.7 ms` on the clean-cone timing cohort). Across the `50/50` pooled clean+dirty mix—where dirty cones legitimately trigger suffix replay—pooled p95 is `1.0177x` gold (`165.9 ms` vs. `163.0 ms`; p50 is faster at `139.4 ms` vs. `148.7 ms`). More importantly, our preregistered `volatile_tail_prefix_cache` comparator demonstrated that *if* the serving system can place mutable spans at the end of the prompt (`[A, B, X]`), simple prefix truncation achieves `0.5000` probe AUROC and `0.00000` KL at **`74.1 ms` p50 (`0.50x` gold)**—firing `volatile_tail_matches_at_le_2x_latency = true` and narrowing our verdict to `regime-bounded`.

## 5. Regime Map: When Chunked-WY State Surgery Is (and Is Not) Warranted

To prevent misapplication, we codify the exact four-way decision table implied by `Experiment 1` through `Experiment 3`:

1. **Prompt layout is reorderable (RAG document packs, unordered user-attribute cards):** Place mutable or revocable documents in a **volatile tail** `[Frozen System + Stable Docs | Volatile Span X]`. Prefix caching (`vLLM` / `SGLang`) handles retraction via zero-error pointer truncation (`74.1 ms` p50). Do *not* run operator-exact state surgery.
2. **Chronology is fixed AND downstream turns reasoned over $X$ (Dirty Cone):** Cross-layer attention has already written $X$-dependent semantics into suffix hidden states. Route via `EK5` provenance to **checkpoint rollback + suffix replay** (`gold_delete_and_rebuild` from $S(A)$).
3. **Chronology is fixed, suffix $B$ is causally independent (Clean Cone), AND regulatory/security threat model requires residual-state erasure:** Run **Operator-Exact Chunked-WY Surgery + KV Slot Excision**. This is the exact regime where `ek5_routed_operator_exact_wy` eliminates `P4` hidden-state detectability (`0.7747 -> 0.5661`) and cuts collateral KL `3.2x` without re-prefilling $|B|$ (`0.727x` clean p95, improving further at `4K–8K+` lengths).
4. **Pure softmax Transformer (0 linear-attention / SSM layers):** No `GatedDeltaNet` state exists; standard KV-cache eviction + RoPE re-indexing (`CacheBlend`-style selective attention refresh) applies directly.

## 6. Falsifiers and Failure Conditions

Our regime-qualified claim would be falsified under any of the following concrete tests:

1. **Fused-prefill crossover falsifier:** On `32K–128K` context lengths with FlashLinearAttention / Triton fused prefill kernels (`fla`), our PyTorch `solve_triangular` chunked-WY implementation (`C = 32`) still stores intermediate $(k_t, g_t, \beta_t)$ tensors (~`18 layers x H x T x d_k` bytes). If memory-bandwidth cost of reading cached $(k_t, g_t, \beta_t)$ exceeds fused forward re-prefill of $B$ even on 100% clean cones at `32K` tokens, then `gold_delete_and_rebuild` wins unconditionally unless $(k_t, g_t, \beta_t)$ are recomputed lazily or quantized.
2. **Router false-negative falsifier:** Our `EK5` + operator-norm router achieved `0.8935` AUROC (`Experiment 2`), not `1.0000`. On subtle implicit dirty cones where no explicit `EK5` citation edge exists and lexical/spectral shift falls below threshold, misrouting a dirty cone to zero-replay WY surgery leaves downstream inferred facts in $B$ unedited (`P3` `1.67 pp` residual gap).
3. **Nonlinear state-space falsifier:** Chunked-WY affine cancellation relies strictly on state-linear recurrence $S_t = A_t(x_t) S_{t-1} + B_t(x_t)$ (which holds for `GatedDeltaNet`, `DeltaNet`, `Mamba-2`, `RWKV-6/7`, and `GLA`). Recurrent architectures with nonlinear state-to-state activation functions $S_t = \tanh(W S_{t-1} + U x_t)$ (such as `minGRU` variants with state-dependent gates or `TTT-MLP` nonlinear fast weights) break homogeneous superposition and cannot use exact operator subtraction.

## 7. Limitations

First, **single hybrid backbone family (`Qwen/Qwen3.5-2B-Base`):** While `Qwen3.5-2B-Base` exercises genuine wild pretrained `GatedDeltaNet` + softmax hybrid weights (`18 + 6` layers), this study benchmarks `Qwen3.5-2B-Base` rather than `7B–72B` hybrid checkpoints (`Qwen3.5-9B/27B`, `Jamba-1.5`, or `Nemotron-H`). Larger models may exhibit stronger or weaker cross-layer residual coupling on nominal clean cones.

Second, **storage overhead of suffix transition cache:** Exact chunked-WY subtraction requires retaining either checkpoint $S(A), S(A+X)$ around revocable spans plus per-step normalized keys and scalar gates $(k_t, g_t, \beta_t)$ across the 18 linear layers. Unlike full KV caching on all 24 layers, storing $(k_t, g_t, \beta_t)$ omits value vectors $v_t \in \mathbb{R}^{d_v}$ (`~50%` smaller than a full KV cache on those 18 layers), yet still exceeds the `O(1)` constant-memory footprint of pure streaming inference that discards all token-level history.

Third, **imperfect cryptographic indistinguishability (`P4 = 0.5661` vs. `0.5000`):** Although `0.5661` AUROC represents a dramatic reduction from `1.0000` (correction), `0.9153` (`LEACE`), and `0.7747` (`KV-only`), the remaining `0.0661` gap above chance reflects subtle second-order cross-layer perturbations in $\tilde{\theta}_B$ across the 6 interleaved full-attention layers on clean cones. Applications requiring strict bit-for-bit cryptographic deletion (`GDPR` legal erasure audit) must still execute full rollback-and-replay (`gold_delete_and_rebuild`).

Fourth, **sample size on `RetractBench` REPORT (`n = 60`):** While `Experiment 1` ran $n = 200$ REPORT cases and `Experiment 2` swept $n = 40$ + long-context `8,141`-token curves, `Experiment 3`'s 5-probe matrix evaluated $n = 60$ REPORT episodes (`30` clean + `30` dirty), giving `~6–12 pp` binomial granularity per binary probe cell (`P1–P3, P5`).

## 8. Ethics, Security, and Research Status

In-context state retraction directly impacts privacy engineering and AI safety. Our `RetractBench` results carry an important warning for practitioners deploying hybrid recurrent-attention models in regulated environments: **neither prompt-level "forget/ignore" instructions (`P4 = 1.0000`, `P5 = 86.67%`) nor standard KV-cache slot eviction (`P4 = 0.7747`) erases mid-context secrets from linear-attention fast weights.** Organizations claiming runtime context revocation on hybrid SSM/DeltaNet models without either prefix rollback or explicit recurrent-state surgery risk silent data retention inside recurrent caches. Conversely, we emphasize that approximate clean-cone state surgery (`P4 = 0.5661`, `KL = 0.00561`) reduces practical leakage and collateral drift on fixed-order streams, *not* certified zero-bit forensic erasure; where strict legal erasure is mandated, deterministic rollback to pre-span checkpoint $S(A)$ remains the sole exact guarantee.

All experiments used synthetic or public benchmark text spans, open-weight `Qwen/Qwen3.5-2B-Base` checkpoints, and local `128 GB unified-memory ARM64 GPU` hardware with zero user PII or private data. This manuscript is a non-peer-reviewed public preprint (public research preprint, regime-bounded).

## Availability

This manuscript (`manuscript.md`), its typeset PDF (`paper.pdf`), BibTeX citation record (`citation.bib`), and the structured quantitative summary tables (`results/RESULTS.md` and JSON summary) are openly archived under the Apache-2.0 License in the USAXSI Public Research repository (https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-11-28_formal-wfs-and-deltanet-retraction) and on the canonical USA Nexus Super Intelligence research portal (https://usaxsi.com/research/papers/operator-exact-deltanet-retraction/). Internal exploratory runner scripts and historical intermediate working snapshots not required to inspect the reported specifications and summary metrics are omitted from this public archive.

## 10. Conclusion

Hybrid recurrent-attention Transformers break the clean slot-deletion mental model of pure KV caches: removing a token's KV columns leaves its associative imprint alive across every `GatedDeltaNet` fast-weight matrix. By separating causally dependent **dirty cones** (where cross-layer mixing makes suffix replay unavoidable) from causally independent **clean cones** (where affine operator linearity holds), and accelerating exact homogeneous transition products $\prod_t \alpha_t (I - \beta_t k_t k_t^\top)$ via `chunk_size = 32` **chunked-WY triangular solves** (`6.52e-9` precision), `ek5_routed_operator_exact_wy` collapses white-box residual probe detectability on `Qwen/Qwen3.5-2B-Base` from `1.0000` / `0.9153` / `0.7747` down to **`0.5661`**, cuts bystander collateral KL **`3.2x`** (`0.00561`), scales to **`8,141` suffix tokens** (`0.11%` Layer-0 state error), and beats full rebuild p95 latency on clean cones (`0.727x`). Equally important, our volatile-tail control proves that whenever prompt layout can place mutable spans at the tail, ordinary prefix truncation wins at `0.50x` latency with zero error—fixing the exact systems niche where operator-exact recurrent state surgery belongs.

## References

1. Bourtoule, L., Chandrasekaran, V., Choquette-Choo, C. A., et al. (2021). Machine unlearning. In *2021 IEEE Symposium on Security and Privacy (SP)* (pp. 141-159). <https://doi.org/10.1109/SP40001.2021.00019>
2. Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention is all you need. *Advances in Neural Information Processing Systems, 30*. <https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html>
3. Zhang, Z., Sheng, Y., Zhou, T., et al. (2023). H2O: Heavy-Hitter Oracle for efficient generative inference of large language models. *Advances in Neural Information Processing Systems, 36*. <https://arxiv.org/abs/2306.14048>
4. Qwen Team. (2026). *Qwen3.5 Technical Report: Hybrid Gated-DeltaNet and Softmax Attention Models*. Alibaba Group. <https://huggingface.co/Qwen/Qwen3.5-2B-Base>
5. Yang, S., Kautz, J., & Hatamizadeh, A. (2025). Gated Delta Networks: Improving Mamba2 with Delta Rule. In *International Conference on Learning Representations (ICLR 2025)*. <https://arxiv.org/abs/2412.06464>
6. Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020). Transformers are RNNs: Fast autoregressive transformers with linear attention. In *Proceedings of ICML 2020* (pp. 5156-5165). <https://proceedings.mlr.press/v119/katharopoulos20a.html>
7. Schlag, I., Irie, K., & Schmidhuber, J. (2021). Linear transformers are secretly fast weight programmers. In *Proceedings of ICML 2021* (pp. 9355-9366). <https://proceedings.mlr.press/v139/schlag21a.html>
8. Belrose, N., Ravfogel, S., Shauli, R., Cotterell, R., & Biderman, S. (2023). LEACE: Perfect linear concept erasure in closed form. *Advances in Neural Information Processing Systems, 36*. <https://arxiv.org/abs/2306.03819>
9. Yang, S., Wang, B., Zhang, Y., Shen, Y., & Kim, Y. (2024). Parallelizing linear transformers with the delta rule over sequence length. *Advances in Neural Information Processing Systems, 37*. <https://arxiv.org/abs/2406.06484>
10. Dao, T., & Gu, A. (2024). Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. In *Proceedings of ICML 2024*. <https://arxiv.org/abs/2405.21060>
11. Rimsky, N., Gabrieli, N., Schulz, J., Tong, M., Hubinger, E., & Turner, A. M. (2024). Steering Llama 2 via Contrastive Activation Addition. In *Proceedings of ACL 2024* (pp. 15504-15522). <https://doi.org/10.18653/v1/2024.acl-long.828>
12. Kwon, W., Li, Z., Zhuang, S., et al. (2023). Efficient memory management for large language model serving with PagedAttention. In *Proceedings of ACM SOSP 2023* (pp. 611-626). <https://doi.org/10.1145/3600006.3613165>
13. Zheng, L., Yin, L., Xie, Z., et al. (2024). SGLang: Efficient execution of structured language model programs. *Advances in Neural Information Processing Systems, 37*. <https://arxiv.org/abs/2312.07104>
14. Yao, J., Li, H., Liu, Y., et al. (2025). CacheBlend: Fast large language model serving for RAG with cached knowledge fusion. In *Proceedings of EuroSys 2025*. <https://arxiv.org/abs/2405.16444>
15. Bischof, C., & Van Loan, C. (1987). The WY representation for products of Householder matrices. *SIAM Journal on Scientific and Statistical Computing, 8*(1), s2-s13. <https://doi.org/10.1137/0908009>
