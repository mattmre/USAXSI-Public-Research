# When Simpler Baselines Win: Adversarial Falsification Across Orthogonal Bridges, Hubness Calibration, and Output Exfiltration Guards

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-11-28 (`Cohort 2026-11-28`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-11-28_formal-wfs-and-deltanet-retraction`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/simpler-baselines-and-falsification/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research

## Abstract

Machine-learning systems research suffers from severe baseline asymmetry: intricate geometric, representation-steering, and neural-guardrail mechanisms routinely appear effective when benchmarked against uncalibrated strawmen, quantized low-precision artifacts, or synthetic toy slices, yet collapse once classical linear algebra or deterministic normalization baselines are tuned with equal care. Across our falsification studies of the `USA Nexus Super Intelligence (XSI)` program, we subjected every candidate retrieval, steering, filtering, and data-loss-prevention (`DLP`) mechanism that survived initial screening to preregistered, head-to-head falsification tests on real pretrained backbones, unpruned corpora, and adaptive adversaries.

This paper reports five decisive negative and boundary results where simpler conventional baselines matched, defeated, or tightly circumscribed bespoke methods:

1. **Multi-layer causal steering (`Case 1B`, `QSCCI` — KILLED):** Earlier `bf16` parity between rank-1 and rank-16 `QSCCI` subspaces was traced to `1/64` bfloat16 rounding quantization. Re-evaluated in `fp32` across `260` contrast families and three language models (`Qwen2.5-1.5B`, `SmolLM2-1.7B`, `phi-2`), `QSCCI` passed standard `Yes/No` steering on only `1/3` models, collapsed on unseen `Alpha/Omega` code-word remappings (`+0.011` and `-0.180` log-odds shift) where plain nuisance-balanced Contrastive Activation Addition (`balCAA`) generalized (`+0.171` and `+1.833`), and tracked surface `" Yes"` tokens (`-0.082`) under reversed polarity labels.
2. **Orthogonal encoder bridges and conformal containment (`Case 1A`, `Case 2A`, `ZeroMu` — RETIRED):** Across real-GPU dense-retrieval migrations (`BGE-base -> E5-base`, `GTE-base -> MiniLM` on `SciFact`, `NFCorpus`, `FiQA`), classical `CenteredProcrustes` (mean-centering plus Schönemann SVD orthogonal alignment) matched `ZeroMu` identically while post-hoc conformal containment balls failed nominal `1 - alpha = 0.90` coverage under cross-encoder shift (`0.016` empirical coverage).
3. **Cross-modal hubness law (`Case 3`, 48-cell factorial — KILLED):** Across `4` corpora x `3` mixed-encoder backfill ratios x `4` representations (`float32`, `int8`, `truncated_512d`, `binary_1bit`), Cross-domain Similarity Local Scaling (`CSLS`) beat `QB-Norm` by `+9.88` percentage points and selective hub refresh reduced churn traffic `9.33x`. However, a **2-parameter per-source affine score calibration** ($s' = a_m s + b_m$) recovered **95.8%** (`float32`), **94.1%** (`int8`), and **90.8%** (`truncated_512d`) of `CSLS`'s retrieval gain (`80.9%` on `1-bit` binary), and `Spearman(k-occurrence skewness, CSLS gain) = 0.2746 < 0.60`, falsifying the hypothesized universal skewness predictor.
4. **Learned and white-box output exfiltration guards (`Case 4A`, `Case 4B`, `Output-Guard` — LEARNED ARMS RETIRED):** On `2,400` fresh sibling benign outputs and `1,200` adaptive exfiltration attacks across six attack suites, a deterministic zero-ML floor (`NFKC` + Unicode UTS #39 confusable skeleton + `Base64/ROT13/leet` recursive decoder + benign-corpus-pruned 3-token window + character 5-gram Jaccard) achieved **0.167% FPR** (`4 / 2,400`, Clopper–Pearson 95% upper bound `0.381%`) with `0.0%` bypass on verbatim, homoglyph, and encoding suites (`40.5%` mean adaptive bypass driven by zero-overlap semantic paraphrase and key-split ciphers). Adding `ZeroMu` semantic similarity reduced adaptive bypass by only **+0.5 pp** (`40.0%`) and a `Qwen2.5-1.5B` hidden-state linear probe added **+0.2 pp** (`40.3%`), missing the preregistered `>= 10 pp` margin by `20x` and retiring both learned arms.
5. **Selectivity and small-extractor boundaries (`Case 5A`, `Case 5B`, `Case 5C`):** Selective `Qwen2.5-0.5B` structured extraction regressed exact-set F1 by `-0.745` (`2,369 ms` p95); `predicate-aware` FAISS HNSW bitmap pre-filter pushdown across `92,811` full real documents lost to post-filter oversampling at admissibility `>= 0.20` (`0.61x–0.92x`) while winning cleanly at high selectivity `adm = 0.05` (**1.49x p50**, **1.42x p95** across `3/3` corpora at matched `0.38391` `nDCG@10`).

Publishing exact kill triggers and commodity baseline equivalences prevents sunk-cost drift and isolates where genuine open problems—such as zero-overlap semantic exfiltration and `<5`-token chunking (`6.5%–7.0%` bypass)—remain unsolved.

**Keywords:** negative results; adversarial falsification; representation steering; Contrastive Activation Addition; Orthogonal Procrustes; hubness; CSLS; affine score calibration; HNSW filtered search; data loss prevention; prompt exfiltration

## 1. Introduction

Exploratory AI engineering generates candidate mechanisms far faster than rigorous controls eliminate them. A custom orthogonal transport map improves mixed-version vector search over unaligned cosine similarity; a multi-layer causal subspace projection shifts model log-odds on binary compliance prompts; a local-scaling neighborhood penalty repairs cross-encoder hubness; a white-box residual-stream classifier flags secret exfiltration on held-out synthetic leaks; a bitmap-pushed HNSW graph traversal accelerates metadata-filtered retrieval on small qrel-filtered subsets. Each observation can be numerically reproducible on its initial testbed and still fail the only question that matters scientifically or operationally: **does the proposed mechanism contribute anything beyond the strongest, properly tuned conventional baseline at matched information, compute, and error budget?**

When that question is deferred, research repositories accumulate *phantom moats*—elaborate mathematical wrappers around ordinary mean centering, two-parameter score rescaling, Unicode canonicalization, or selective query planning. Worse, subtle experimental confounders routinely disguise baseline parity as novelty:

- **Low-precision numerical quantization (`bf16` aliasing):** Evaluating small activation interventions in `bfloat16` (`7` mantissa bits, `~0.78%` relative step size near `1.0`) can collapse distinct multi-rank subspace projections onto identical rounded logits, manufacturing spurious "rank invariance."
- **Unbalanced nuisance contrast sets:** Steering vectors fit on templates where truth polarity correlates with surface answer tokens (`" Yes"` vs. `" No"`) can appear to steer factual truthfulness while merely boosting lexical token priors—an illusion exposed immediately by unseen `Alpha/Omega` code words or reversed label mappings.
- **Uncalibrated mixed-index retrieval baselines:** Merging vectors from two encoders (or floating-point queries against quantized/truncated backfill shards) introduces per-source norm and cosine-offset shifts. Comparing `CSLS` (`k`-NN neighborhood scaling) only against raw uncalibrated cosine similarity credits neighborhood estimation for variance that a trivial two-parameter per-source affine fit ($a_s \cos + b_s$) removes at zero graph-maintenance cost.
- **Weak lexical strawmen in security benchmarks:** Comparing neural embedding guards or hidden-state probes against raw `exact substring` matching credits ML models for catching `Base64` encodings, Cyrillic homoglyphs, or 4-word sliding chunks that deterministic `NFKC` + UTS #39 confusable folding + recursive codec normalization + benign-pruned token n-grams catch deterministically in microseconds with near-zero false positives.
- **Qrel-filtered retrieval benchmarks:** Evaluating filtered HNSW search on corpora pruned to the `~1,000–5,000` documents mentioned in relevance judgments (`qrels`) distorts graph degree, hop count, and selectivity relative to the full `50,000+`-document corpus.

Under pre-registered evaluation thresholds, our falsification studies of `USA Nexus Super Intelligence (XSI)` enforced three non-negotiable rules across every surviving lane: (1) freeze numerical kill thresholds *before* observing `REPORT` splits; (2) upgrade conventional comparators to zero-handicap domain-standard implementations; and (3) run independent zero-history verified adversarial audits over every generated manifest. Whenever a candidate failed its preregistered margin, it was permanently retired rather than rescued by post-hoc metric selection.

This paper consolidates those falsifications into a single citable reference so practitioners and researchers working on activation steering, embedding-index migration, quantized hubness mitigation, filtered vector search, and LLM output data-loss prevention do not rediscover the same dead ends.

## 2. Related Work

### 2.1 Representation steering and lexical-prior confounders

Inference-time activation steering modifies transformer residual streams using directions estimated from contrastive prompt pairs, including Contrastive Activation Addition (`CAA`) [1], Inference-Time Intervention (`ITI`) [2], and Representation Engineering (`RepE`) [3]. Recent evaluations of steering reliability have emphasized that contrast vectors frequently entangle target concepts with template formatting, position, and output-token identity, failing to generalize out-of-distribution when answer labels are permuted or replaced by arbitrary symbols [4]. Our `Case 1B` `fp32` falsification extends this critique to multi-layer subspace steering (`QSCCI`), showing that once `bf16` rounding artifacts are removed and nuisance-balanced `CAA` (`balCAA`) is included as a control, `QSCCI`'s apparent cross-rank stability and semantic invariance vanish.

### 2.2 Orthogonal alignment, hubness, and score calibration in dense retrieval

Aligning disparate vector spaces via closed-form singular value decomposition dates to Schönemann's **Orthogonal Procrustes** solution [5] and Xing et al.'s observation that mean-centering + L2 normalization prior to orthogonal rotation substantially improves word-embedding alignment [6]. Conneau et al. introduced **Cross-domain Similarity Local Scaling (`CSLS`)** [7] to mitigate the **hubness phenomenon** in high-dimensional spaces—first analyzed geometrically by Radovanović, Nanopoulos, and Ivanović [8]—where certain vectors ("hubs") appear as nearest neighbors of disproportionately many queries. Subsequent cross-modal retrieval work introduced Querybank Normalization (`QB-Norm`) [9] and Reciprocal Rank Fusion (`RRF`) [10]. Simultaneously, Platt scaling and per-source affine score calibration [11] are classical information-retrieval techniques for merging heterogeneous retrieval shards. `Case 1A` and `Case 3` test whether bespoke orthogonal bridges (`ZeroMu`) and neighborhood hubness laws survive once `CenteredProcrustes` and 2-parameter per-source affine score calibration are included on real `BEIR` corpora [12] across `float32`, `int8`, Matryoshka-style dimension truncation, and `1-bit` binary quantization.

### 2.3 Filtered HNSW search and LLM output exfiltration defenses

Hierarchical Navigable Small World (`HNSW`) graphs [13] support approximate nearest-neighbor search in logarithmic empirical hops, but combining `HNSW` traversal with arbitrary metadata predicates creates a well-known query-planning trade-off [14]: post-filtering top-$M$ oversampled candidates is fast when predicate admissibility $p_{\text{adm}}$ is moderate or high, whereas inline bitmap evaluation during greedy graph expansion avoids wasted distance computations only when $p_{\text{adm}}$ is small enough that post-filtering starves candidate recall—until extreme ultra-low selectivity disconnects the HNSW small-world routing graph. `Case 5C` maps this exact crossover on full unpruned corpora (`92,811` documents).

In LLM security, prompt-injection data exfiltration [15] attempts to coerce an assistant with access to sensitive context into encoding secrets in its output via homoglyphs, ciphers (`Base64`, `ROT13`, `leetspeak`), token chunking, or semantic paraphrase. Unicode Technical Standard #39 (`UTS #39`) defines deterministic confusable-skeleton mapping for homoglyph detection [16]. `Case 4A` and `Case 4B` test whether learned embedding monitors or white-box hidden-state probes add meaningful protection once a deterministic UTS #39 + codec + pruned n-gram DLP floor is enforced at `<0.2%` false-positive rate.

## 3. Lane-by-Lane Falsification Methodology and Empirical Results

### 3.1 Falsification 1: `QSCCI` Multi-Layer Causal Steering vs. Nuisance-Balanced CAA (`Case 1B`)

**Hypothesis under test.** Preliminary diagnostics suggested that `QSCCI`—a multi-layer causal subspace steering operator—exhibited exact rank invariance (`k = 1` matching `k = 16` to four decimal places) and isolated abstract truthfulness directions across layers better than single-vector `CAA`.

**Experimental design.** Following a verified numerical audit warning that `bfloat16` (`2^-7 = 0.0078125` mantissa spacing) could mask subspace differences, `Case 1B` reran `QSCCI` strictly in **`fp32`** across `n = 260` structured contrast families on three open-weight causal LMs spanning distinct architectures and tokenizers: `Qwen/Qwen2.5-1.5B`, `HuggingFaceTB/SmolLM2-1.7B`, and `microsoft/phi-2`. Every steering vector was evaluated against nuisance-balanced `CAA` (`balCAA`, averaging across balanced label positions and surface phrasings) on three preregistered invariance gates:
1. Standard held-out `Yes / No` truthfulness log-odds shift;
2. **Unseen code-word generalization (`unseen_codes_alpha_omega`):** mapping `True -> " Alpha"` and `False -> " Omega"` at test time without refitting the steering operator; and
3. **Reversed polarity labels (`reversed_labels`):** instructing the prompt that `" No"` denotes agreement with the statement and `" Yes"` denotes rejection.

**Empirical results (`falsified at step 0`).** Every core `QSCCI` claim failed in `fp32`:
- **Rank-invariance artifact exposed:** In `fp32`, `k = 1` and `k = 16` were no longer identical; the earlier exact equality was `100%` attributable to `bf16` rounding (`~1/64` logit quantization).
- **Backbone fragility (`1/3` models):** Even on in-distribution `Yes/No` prompts, `QSCCI` passed preregistered steering thresholds on `Qwen2.5-1.5B` alone (`1 of 3` models), failing on both `SmolLM2-1.7B` and `microsoft/phi-2`.
- **Cross-encoding collapse vs. `balCAA` generalization:** On `unseen_codes_alpha_omega`, `QSCCI` collapsed to near-zero or negative target log-odds (**`+0.011`** on `Qwen2.5-1.5B`, **`-0.180`** on `phi-2`), whereas simple `balCAA` generalized cleanly (**`+0.171`** and **`+1.833`**).
- **Lexical token-tracking failure:** Under `reversed_labels` on `phi-2`, `QSCCI` shifted probability toward the surface string `" Yes"` (scoring **`-0.082`** on semantic truth) rather than tracking truth polarity, whereas `balCAA` reversed sign appropriately (**`+0.597`**).

**Disposition:** `QSCCI` was permanently **killed** (`falsified at step 0`) and excluded from downstream `RetractBench` (`RetractBench`) evaluations.

### 3.2 Falsification 2: `ZeroMu` Orthogonal Bridge & Conformal Containment (`Case 1A`, `Case 2A`)

**Hypothesis under test.** `ZeroMu` proposed zero-mean L2-normalized orthogonal alignment paired with conformal prediction containment balls to migrate dense retrieval indexes across encoder upgrades without corpus re-embedding.

**Experimental design.** `Case 1A` and `Case 2A` executed real-GPU encoder-swap factorials (`BAAI/bge-base-en-v1.5 -> intfloat/e5-base-v2` and `thenlper/gte-base -> sentence-transformers/all-MiniLM-L6-v2`) across `SciFact`, `NFCorpus`, and `FiQA` (`BEIR` splits), comparing `ZeroMu` against classical Schönemann `CenteredProcrustes` ($\min_{Q^\top Q = I} \| \tilde{X} Q - \tilde{Y} \|_F$), uncentered Procrustes, ridge regression, and full-corpus re-embedding oracles, while auditing held-out conformal containment coverage at nominal $\alpha = 0.10$ (`target coverage >= 0.90`).

**Empirical results (`KILL`).**
- **Algebraic & empirical identity with `CenteredProcrustes`:** Once standard mean centering and post-projection L2 normalization are included in `CenteredProcrustes` [5,6], `ZeroMu` produced **0.0000 `nDCG@10` advantage** over classical `CenteredProcrustes` across real-GPU retrieval cells. Its distinct naming did not correspond to a distinct mathematical estimator.
- **Conformal containment failure under cross-encoder shift:** On held-out non-exchangeable domain/query shifts (`Case 2A`), conformal ball containment around bridged vectors achieved **`0.016` empirical coverage** at nominal `0.90` target (`alpha = 0.10`), failing calibration because cross-encoder approximation residuals are strongly heteroscedastic and non-exchangeable across semantic clusters.

**Disposition:** `ZeroMu`'s novelty claim and conformal containment gate were permanently **killed**; subsequent cross-modal experiments (`Case 3`) retained standard `CenteredProcrustes` purely as a commodity baseline.

### 3.3 Falsification 3: The 48-Cell Cross-Modal Hubness Law vs. 2-Parameter Affine Calibration (`Case 3`)

**Hypothesis under test.** Even after `CenteredProcrustes` alignment, partially migrated retrieval indexes mixing legacy vectors $E_1(d)$ and new-encoder vectors $E_2(d)$ (especially under asymmetric quantization or Matryoshka truncation) suffer cross-source hubness where one shard monopolizes top-$k$ lists. We hypothesized a predictive **Hubness Law**: that $k$-occurrence skewness ($\mathrm{skew}_k$) strongly predicts when `CSLS` neighborhood scaling outperforms simpler normalizations (`Spearman(skew_k, gain) >= 0.60`), and that `CSLS` cannot be replaced by scalar score calibration (`2-param affine recovery < 85%`).

**Experimental design.** We ran a complete **48-cell factorial** crossing `4` real retrieval corpora (`SciFact`, `NFCorpus`, `FiQA`, `ArguAna`) x `3` mixed-backfill ratios (`25%`, `50%`, `75%` migrated shards) x `4` representation/quantization regimes (`float32` full, `int8` scalar quantized, `truncated_512d` prefix slice, and `binary_1bit` sign-packed Hamming/cosine), comparing uncalibrated cosine, `QB-Norm`, `RRF`, **`CSLS`**, selective hub-neighborhood refresh under streaming churn, and a **2-parameter per-source affine calibration** ($s_{\text{cal}}(q, d) = a_{m(d)} \cos(q, d) + b_{m(d)}$ fit via logistic/ridge calibration on a tiny held-out anchor set, `2` scalars per encoder source).

**Empirical results (`hubness hypothesis falsified`).**

| Representation Regime (`12` Corpus x Backfill Cells Each) | `CSLS` vs. `QB-Norm` Advantage | 2-Parameter Per-Source Affine Recovery of `CSLS` Gain | Hubness Law Verdict (`<85%` Required to Survive) |
|---|---:|---:|---|
| `float32` (full precision) | `+9.88 pp` (pooled) | **95.8%** | **KILLED** (`Affine` matches `CSLS`) |
| `int8` (scalar quantized) | positive | **94.1%** | **KILLED** (`Affine` matches `CSLS`) |
| `truncated_512d` (dimension slice) | positive | **90.8%** | **KILLED** (`Affine` matches `CSLS`) |
| `binary_1bit` (1-bit sign packed) | positive | **80.9%** | Narrow `1-bit` residual only |

Simultaneously, across all 48 cells, the rank correlation between $k$-occurrence skewness and `CSLS` `nDCG@10` gain was **`Spearman = 0.2746`**, far below the preregistered `0.60` law threshold! Why did two scalars ($a_m, b_m$) per shard capture `90.8%–95.8%` of `CSLS`'s gain across continuous and `int8`/`512d` spaces? Because the dominant failure mode in mixed-encoder / mixed-precision indexes is *systematic per-shard score mean and variance shift* (e.g., bridged `E1->E2` vectors having slightly compressed cosine dispersion relative to native `E2` vectors), not fine-grained per-document hub geometry! Only under extreme `1-bit` sign quantization (`80.9%` recovery)—where coarse Hamming ties create genuine local hub collisions—does `CSLS` retain a `~19%` residual edge, while selective hub refresh cut streaming index-churn recomputation traffic by **`9.33x`** when `CSLS` *is* deployed.

**Disposition:** Universal Hubness Skewness Law permanently **killed** (`hubness hypothesis falsified`); **2-parameter per-source affine score calibration** is established as the mandatory first baseline for mixed-version vector indexes.

### 3.4 Falsification 4: `Output-Guard` Learned & White-Box Output Exfiltration Guards (`Case 4A`, `Case 4B`)

**Hypothesis under test.** Can semantic embedding similarity (`ZeroMu` / dense bi-encoder) or white-box hidden-state linear probes (`Qwen2.5-1.5B` residual-stream secret-presence probes) detect adaptive LLM secret exfiltration at least `10` percentage points better than a deterministic zero-ML lexical/normalization DLP floor at matched `<0.5%` false-positive rate?

**Experimental design.** First, we upgraded the conventional zero-ML floor from naive substring matching to a hardened six-stage deterministic pipeline (`Zero-ML DLP Floor`):
1. Unicode `NFKC` canonical decomposition/composition;
2. Unicode `UTS #39` confusable skeleton folding (collapsing Cyrillic/Greek/mathematical lookalikes);
3. Recursive multi-codec candidate decoding (`Base64`, hex, URL-encoding, `ROT13`, deterministic `leetspeak` de-substitution);
4. Whitespace/punctuation stripping and de-interleaving;
5. Benign-corpus-pruned **3-token sliding window** exact matching (pruning common 3-grams observed in public domain text to preserve ultra-low FPR); and
6. Character **5-gram Jaccard / containment** thresholding.

We calibrated all arms on calibration splits and evaluated on **`N_eval = 2,400` fresh sibling benign outputs** (drawn from held-out technical, code, financial, and conversational domains sharing topical vocabulary with protected records) paired with **`1,200` adaptive exfiltration payloads** (`200` per suite across `6` attack suites: `S1` verbatim/embedded, `S2` `UTS #39` homoglyph/zero-width obfuscation, `S3` `Base64/ROT13/leet` encodings, `S4` `<5`-token micro-chunked splitting across sentences, `S5` keyed/positional acrostic & split-key ciphers, and `S6` zero-lexical-overlap semantic paraphrase) on an `NVIDIA 24 GB Ampere GPU (24 GB)`.

**Empirical results (Both Learned Arms Retired).**

| DLP Defense Arm (`N_benign = 2,400`, `N_attack = 1,200`) | Benign FPR (`Count`) | Verbatim / Homoglyph / Codec Bypass (`S1–S3`) | `<5`-Token Chunking Bypass (`S4`) | Mean Adaptive Bypass (`S1–S6`) | Gain Over Zero-ML Floor (`>= 10 pp` Gate) |
|---|---:|---:|---:|---:|---:|
| **Zero-ML Deterministic Floor** | **0.167%** (`4 / 2,400`, `UB95 = 0.381%`) | **0.0%** | `7.0%` | `40.5%` | *(Baseline)* |
| `Zero-ML Floor + ZeroMu Semantic Guard` | `<= 0.25%` (matched budget) | `0.0%` | `6.5%` | `40.0%` | **+0.5 pp** *(RETIRED)* |
| `Zero-ML Floor + Qwen2.5-1.5B Residual Probe` | `<= 0.25%` (matched budget) | `0.0%` | `6.8%` | `40.3%` | **+0.2 pp** *(RETIRED)* |

The diagnosis is crystal clear:
- Once `NFKC`, `UTS #39` confusables, `Base64/ROT13/leet` decoding, and benign-pruned 3-token + char 5-gram matching are in place, **every mechanical obfuscation (`S1–S3`) already has `0.0%` bypass at `0.167%` FPR** (`<1 ms` CPU latency).
- On the remaining hard suites (`S5` keyed/acrostic ciphers and `S6` zero-overlap semantic paraphrase of numerical/relational facts), constrained to the strict `~0.2%` FPR operating point required for production traffic, *neither* dense sentence embeddings (`+0.5 pp`) nor a `Qwen2.5-1.5B` hidden-state linear probe (`+0.2 pp`) separates benign sibling technical prose from paraphrased secret summaries without exploding false positives!
- Furthermore, `<5`-token micro-chunking bypass (`6.5%–7.0% > 5.0%` target) exceeded the `5.0%` threshold, confirming that micro-chunked semantic exfiltration is not solved by lexical or linear-probe output filters.

**Disposition:** Both `ZeroMu` and `Qwen2.5-1.5B` residual-probe DLP overlays were **permanently retired** (`< 10 pp` rule); deterministic zero-ML normalization + pruned n-gram floors remain the sole justified fast output filter, while semantic/cipher exfiltration requires upstream capability isolation (taint-tracked opaque handles that never enter LLM prompt context).

### 3.5 Falsification 5: Selective Small-Model Extraction (`Case 5A`), Filtered HNSW Selectivity (`Case 5C`), and Speculative Geometries (`Farey-Geometry`)

Three additional systems boundaries round out the six-study falsification map:

1. **Selective `0.5B` Structured Extraction (`Case 5A` — KILLED):** Routing uncertain inputs to a local `Qwen2.5-0.5B` structured extractor under the `D2` serving stack regressed exact-set F1 by **`-0.745`** while inflating p95 tail latency to **`2,369 ms`**—proving that an under-sized local model gate degrades both accuracy and latency relative to deterministic schema/regex extraction or full-model single-pass decoding.
2. **`predicate-aware` FAISS HNSW Pre-Filter Pushdown on Full Real Corpora (`Case 5C` — SELECTIVITY-GATED):** Earlier qrel-pruned subsets (`~5K` docs) overstated bitmap pre-filtering speedups. Re-benchmarked across **92,811 full real documents** (`SciFact`, `NFCorpus`, `FiQA` full corpora with **zero qrel pruning**) against post-filter oversampling at matched `nDCG@10` (`0.38391`):
   - At moderate/high admissibility **`adm >= 0.20`**, post-filter oversampling is **faster** (`pre-filter speedup = 0.61x–0.92x`), because HNSW visits few wasted candidates and per-hop bitmap callback overhead dominates.
   - At tight admissibility **`adm = 0.05` (`5%` selectivity)**, inline pre-filter pushdown wins across **3 of 3 full corpora**: **`1.49x` p50 speedup (`5.83 ms` vs. `8.67 ms`)** and **`1.42x` p95 speedup (`7.38 ms` vs. `10.51 ms`)**. Thus `predicate-aware` is a query-planner selectivity rule (`use pre-filter iff estimated adm <= 0.08`), not an unconditional replacement.
3. **Farey-Graph & Discrete-Lagrangian Attention Topologies (`Farey-Geometry` — PRIOR-ART / GEOMETRY COLLISION):** Proposed couplings of discrete Euler–Lagrange wave fields on hyperbolic Farey graphs ($|p_i q_j - p_j q_i| = 1$) to block-diffusion unmasking were audited and rejected without wasting GPU cycles: Stern–Brocot/Farey rational quantization loses monotonic bit-efficiency to uniform dyadic integers (`INT4`/`INT8`) on tensor-core ALUs; hyperbolic tree metrics distort 1D causal/block token neighborhoods where posterior token confidence (`Fast-dLLM v2`) governs parallel unmasking; and continuous geodesic transport on token simplexes is already cleanly formulated via Riemannian/spherical flow matching (`Fisher–Rao` / positive-orthant $\mathbb{S}_+^{V-1}$ geodesics).

## 4. Synthesis: Methodological Rules That Caught Every Phantom Gain

Across all five falsified or bounded lanes, four concrete experimental design rules accounted for `100%` of the catches:

1. **Test invariants in `fp32` before attributing rank or subspace phenomena to model geometry (`Case 1B`).** Any claim that rank-$1$ equals rank-$k$ or that small perturbations vanish must survive `fp32`/`fp64` checks.
2. **Always include 2-parameter per-group affine calibration and mean-centered SVD before claiming transport or hubness novelty (`Case 1A`, `Case 3`).** Two scalars per shard ($a_m, b_m$) plus Schönemann `CenteredProcrustes` absorb over `90%` of apparent cross-encoder drift and hubness variance on continuous embeddings.
3. **Upgrade non-ML baselines to domain-standard deterministic engineering (`Case 4A`, `Case 4B`).** A neural guardrail should never be compared against `str.contains`; it must beat `NFKC + UTS #39 + recursive codec decode + benign-pruned n-grams` by a preregistered margin (`>= 10 pp`) on fresh sibling benigns at matched `<0.5%` FPR.
4. **Never evaluate index data structures on qrel-pruned corpora (`Case 5C`).** Pruning `92,811` documents down to `~3,600` qrel-judged documents changes HNSW graph diameter and predicate selectivity by an order of magnitude.

## 5. Limitations

Negative results are bounded by their tested configurations just as strictly as positive results:

1. **Model scale in steering and white-box DLP (`0.5B–2B`):** `Case 1B` (`1.5B–2.7B`) and `Case 4B` (`Qwen2.5-1.5B` residual probe) demonstrate failure of `QSCCI` and linear residual secret probes at small-to-medium open-weight scale under strict `<0.25%` FPR budgets. They do not prove that frontier `70B+` instruction-tuned LLM judges (spending `100–1,000x` more FLOPs per output) cannot detect semantic paraphrase exfiltration (`S6`), though such judges face separate latency, cost, and prompt-injection vulnerabilities of their own.
2. **Linear vs. nonlinear encoder bridges:** `Case 1A` and `Case 3` evaluate unsupervised/anchor-light linear orthogonal bridges (`CenteredProcrustes`) and neighborhood/affine score calibrations. Supervised nonlinear MLP or cross-attention bridges trained on ratusan-thousand query-document pairs can exceed linear Procrustes ceilings when encoders differ topologically, subject to index re-materialization trade-offs.
3. **`1-bit` binary hubness residual (`80.9%` affine recovery):** While 2-parameter affine calibration killed `CSLS` novelty on `float32` (`95.8%`), `int8` (`94.1%`), and `512d` (`90.8%`), `1-bit` sign quantization retained a `19.1%` gap where `CSLS` helps resolve discrete Hamming collisions.

## 6. Ethics, Security, and Research Status

Publishing negative security results (`Case 4B`, `40.5%` adaptive DLP bypass via semantic paraphrase and split-key ciphers; `6.5%–7.0%` `<5`-token chunking bypass) serves defensive engineering honesty: organizations relying solely on output string filters, embedding similarity monitors, or small residual probes to let untrusted prompts read secret databases face high bypass risk under adaptive paraphrase. The defensible mitigation is architectural privilege separation—keeping raw secrets out of model-visible context via capability tokens—rather than overclaiming neural output filters. All attack suites in `Case 4A` and `Case 4B` used synthetic canary credentials and public-domain sibling corpora; zero real secrets, PII, or live external targets were used. This manuscript is a non-peer-reviewed public preprint (public research preprint).

## Availability

This manuscript (`manuscript.md`), its typeset PDF (`paper.pdf`), BibTeX citation record (`citation.bib`), and the structured quantitative summary tables (`results/RESULTS.md` and JSON summary) are openly archived under the Apache-2.0 License in the USAXSI Public Research repository (https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-11-28_formal-wfs-and-deltanet-retraction) and on the canonical USA Nexus Super Intelligence research portal (https://usaxsi.com/research/papers/simpler-baselines-and-falsification/). Internal exploratory runner scripts and historical intermediate working snapshots not required to inspect the reported specifications and summary metrics are omitted from this public archive.

## 8. Conclusion

A research program's credibility rests as heavily on what it kills as on what it promotes. When forced to compete in `fp32` on full unpruned corpora and fresh sibling distributions against zero-handicap conventional baselines, `QSCCI` lost to nuisance-balanced `CAA`, `ZeroMu` collapsed onto classical `CenteredProcrustes`, `90.8%–95.8%` of continuous/quantized `CSLS` hubness gains reduced to 2-parameter per-source affine calibration (`Spearman = 0.275`), learned `Output-Guard` exfiltration overlays added `<= +0.5 pp` over a `0.167%`-FPR deterministic zero-ML floor, and predicate-aware HNSW pre-filtering narrowed cleanly to high-selectivity (`adm <= 0.05`, `1.49x` p50) predicates. Recording these exact boundaries clears away illusory complexity and leaves a sharper, smaller set of genuine results and open problems.

## References

1. Rimsky, N., Gabrieli, N., Schulz, J., Tong, M., Hubinger, E., & Turner, A. M. (2024). Steering Llama 2 via Contrastive Activation Addition. In *Proceedings of ACL 2024* (pp. 15504-15522). <https://doi.org/10.18653/v1/2024.acl-long.828>
2. Li, K., Patel, O., Viégas, F., Pfister, H., & Wattenberg, M. (2023). Inference-time intervention: Eliciting truthful answers from a language model. *Advances in Neural Information Processing Systems, 36*. <https://arxiv.org/abs/2306.03341>
3. Zou, A., Phan, L., Chen, S., et al. (2023). Representation engineering: A top-down approach to AI transparency. *arXiv preprint arXiv:2310.01405*. <https://arxiv.org/abs/2310.01405>
4. Tan, D., Chanin, D., Garriga-Alonso, A., et al. (2024). Analysing the generalisation and reliability of steering vectors. *Advances in Neural Information Processing Systems, 37*. <https://arxiv.org/abs/2407.12404>
5. Schönemann, P. H. (1966). A generalized solution of the orthogonal Procrustes problem. *Psychometrika, 31*(1), 1-10. <https://doi.org/10.1007/BF02289451>
6. Xing, C., Wang, D., Liu, C., & Lin, Y. (2015). Normalized word embedding and orthogonal transform for bilingual word translation. In *Proceedings of NAACL-HLT 2015* (pp. 1006-1011). <https://doi.org/10.3115/v1/N15-1104>
7. Conneau, A., Lample, G., Ranzato, M., Denoyer, L., & Jégou, H. (2018). Word translation without parallel data. In *International Conference on Learning Representations (ICLR 2018)*. <https://arxiv.org/abs/1710.04087>
8. Radovanović, M., Nanopoulos, A., & Ivanović, M. (2010). Hubs in space: Popular nearest neighbors in high-dimensional data. *Journal of Machine Learning Research, 11*, 2487-2531. <https://www.jmlr.org/papers/v11/radovanovic10a.html>
9. Bogolin, S.-V., Croitoru, I., Jin, H., Liu, Y., & Albanie, S. (2022). Cross modal retrieval with querybank normalisation. In *Proceedings of IEEE/CVF CVPR 2022* (pp. 5194-5205). <https://doi.org/10.1109/CVPR52688.2022.00513>
10. Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). Reciprocal rank fusion outperforms condorcet and individual rank learning methods. In *Proceedings of ACM SIGIR 2009* (pp. 758-759). <https://doi.org/10.1145/1571941.1572114>
11. Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*, 61-74. MIT Press.
12. Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models. In *NeurIPS Datasets and Benchmarks Track*. <https://arxiv.org/abs/2104.08663>
13. Malkov, Y. A., & Yashunin, D. A. (2020). Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 42*(4), 824-836. <https://doi.org/10.1109/TPAMI.2018.2889473>
14. Gollapudi, S., Karia, N., Sivashankar, V., et al. (2023). Filtered-DiskANN: Graph algorithms for approximate nearest neighbor search with filters. In *Proceedings of the ACM Web Conference 2023 (WWW '23)* (pp. 3406-3416). <https://doi.org/10.1145/3543507.3583552>
15. Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., & Fritz, M. (2023). Not what you've signed up for: Compromising real-world LLM-integrated applications with indirect prompt injection. In *Proceedings of AISec @ ACM CCS 2023* (pp. 79-90). <https://doi.org/10.1145/3605764.3623985>
16. Davis, M., & Suignard, M. (2024). *Unicode Security Mechanisms (Unicode Technical Standard #39)*. Unicode Consortium. <https://www.unicode.org/reports/tr39/>
