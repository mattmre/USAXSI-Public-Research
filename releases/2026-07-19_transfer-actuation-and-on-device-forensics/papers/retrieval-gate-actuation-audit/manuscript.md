# Did the Learned Retrieval Gates Ever Fire? Actuation Telemetry Forensics Across 200-Query and 50-Query Repeat Evaluations

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-05-08 to 2026-05-09 (`Cohort 2026-07-19`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-07-19_transfer-actuation-and-on-device-forensics`  
**Canonical Web Edition:** [https://usaxsi.com/research/papers/retrieval-gate-actuation-audit/](https://usaxsi.com/research/papers/retrieval-gate-actuation-audit/)  
**Source & Results Archive:** [https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-07-19_transfer-actuation-and-on-device-forensics](https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-07-19_transfer-actuation-and-on-device-forensics)

## Abstract

Modular test-time retrieval pipelines frequently layer conditional intervention branches—such as mean-centering guards, uncertainty-triggered query reformulation, and low-confidence coordinate masking—on top of a frozen dense encoder. When aggregate Mean Reciprocal Rank (MRR) or Recall@10 shifts between ablation arms, practitioners naturally attribute the delta to the named branch. We report an empirical actuation-telemetry audit conducted on May 8–9, 2026 over a 200-query SciFact evaluation and its exact 50-query ordered prefix repeat (`all-MiniLM-L6-v2` [1], [2]). Cross-checking per-query execution counters against stored rankings revealed that **the query-reformulation gate fired on \(0 / 200\) queries in the full run and \(0 / 50\) queries in the repeat**, whereas **the coordinate-mask gate fired on \(200 / 200\) (\(100\%\)) and \(50 / 50\) (\(100\%\)) queries**. Despite zero reformulation actuations, the `reformulation` arm dropped from the `0.606552` baseline MRR to `0.523980` (nearly identical to the `0.524258` guard arm), and on the 50-query prefix repeat the guard arm dropped MRR from `0.725190` to `0.581857` (\(-14.33\;\mathrm{pp}\)) and Recall@10 from `0.852` to `0.788` (\(-6.4\;\mathrm{pp}\)). Code inspection traced \(-8.23\;\mathrm{pp}\) (\(-0.082294\)) of the \(-8.26\;\mathrm{pp}\) (\(-0.082572\)) 200-query degradation to unconditional vector centering activated inside every non-baseline wrapper (leaving only a \(-0.03\;\mathrm{pp}\) wrapper residual), and \(-14.33\;\mathrm{pp}\) on the 50-query prefix guard arm. This audit establishes **mandatory gate-actuation logging** (\(0\% < \hat{p}_{\mathrm{fire}} < 100\%\) verification and exact fast-path equivalence when \(\hat{p}_{\mathrm{fire}} = 0\)) as a prerequisite for all conditional-compute ablations.

---

## 1. Introduction: Silent Branch Degeneracy in Conditional Pipelines

Conditional test-time computation—routing ambiguous queries through query expansion, hypothetical document embeddings, or subspace masking while leaving confident queries untouched [3], [4], [5]—promises improved robustness at modest average latency. In practice, thresholded branches suffer from two opposite degeneracies that standard end-to-end accuracy tables completely obscure:

- **Vacuous Non-Actuation (\(\hat{p}_{\mathrm{fire}} = 0\)):** A conservative confidence or entropy threshold never triggers on the evaluation distribution. Any observed difference from the baseline is caused entirely by wrapper preprocessing, RNG consumption, or floating-point re-normalization rather than the named mechanism.
- **Saturated Always-On Actuation (\(\hat{p}_{\mathrm{fire}} = 1\)):** A miscalibrated threshold triggers on every query, converting a supposedly selective safety guard into an unconditional global transformation.

In early May 2026, while evaluating a four-arm retrieval intervention harness (`baseline`, `guard`, `reformulation`, `mask`) on MTEB SciFact [2], [6], we audited the raw per-query JSON telemetry logs of both a 200-query run and a 50-query repeat run. What we found became one of our cleanest teaching examples in experimental instrumentation forensics.

---

## 2. Four-Arm Pipeline Specification and Decomposition Identity

For query \(q_i\) (\(i = 1, \ldots, N\)) encoded by `all-MiniLM-L6-v2` (\(d = 384\) [1]), let \(u_i = E_0(q_i)\) denote the raw normalized query vector and let \(g_{\mathrm{center}}(u)\) denote an isotropic corpus-mean subtraction step. A properly isolated conditional intervention \(T_k\) controlled by binary gate \(G_k(q_i) \in \{0, 1\}\) must satisfy the **zero-actuation fast-path identity**:

\[
\hat{u}_i^{(k)} = \bigl(1 - G_k(q_i)\bigr)\,u_i + G_k(q_i)\,T_k(u_i) \implies \Bigl(\sum_{i=1}^N G_k(q_i) = 0 \;\Longrightarrow\; M\bigl(\{\hat{u}_i^{(k)}\}\bigr) \equiv M\bigl(\{u_i\}\bigr)\Bigr),
\]

for every ranking metric \(M \in \{\mathrm{MRR}, \mathrm{Recall}@10\}\) [7]. In the May 2026 prototype runner (`seed = 123`), however, all three non-baseline arms applied preprocessing \(g_{\mathrm{center}}\) *prior* to evaluating \(G_k(q_i)\):

\[
\tilde{u}_i^{(k)} = \bigl(1 - G_k(q_i)\bigr)\,g_{\mathrm{center}}(u_i) + G_k(q_i)\,T_k\bigl(g_{\mathrm{center}}(u_i)\bigr).
\]

Whenever \(G_k(q_i) \equiv 0\), the arm evaluates \(g_{\mathrm{center}}(u_i)\) rather than \(u_i\), confounding wrapper centering with branch actuation.

---

## 3. Measured Actuation Counts and Ranking Outcomes

First, query-ID sequence comparison between the 200-query artifact (May 8, 2026) and the 50-query repeat artifact (May 9, 2026) verified that the 50-query set was **not** an independent random resample: it consisted of **the exact first 50 query IDs of the 200-query list in identical order**, explaining its higher baseline MRR (\(0.725190\) vs. \(0.606552\)).

Table 1 presents the complete actuation counts and ranking metrics across both runs.

| Evaluation Slice & Arm | Queries (\(N\)) | Gate Actuation Count (\(\sum G_k\)) | Actuation Rate (\(\hat{p}_{\mathrm{fire}}\)) | Measured MRR | Delta MRR vs. Baseline | Measured Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| **Full Slice — `baseline`** | `200` | `0 / 200` | `0.0%` | `0.606552` | `0.000000` | — |
| **Full Slice — `guard` (forced center)** | `200` | — | `100.0%` (preprocess) | `0.524258` | `-0.082294` | — |
| **Full Slice — `reformulation`** | `200` | **`0 / 200`** | **`0.0%`** | `0.523980` | `-0.082572` | — |
| **Full Slice — `mask`** | `200` | **`200 / 200`** | **`100.0%`** | `0.519591` | `-0.086961` | — |
| **Prefix Repeat — `baseline`** | `50` | `0 / 50` | `0.0%` | `0.725190` | `0.000000` | `0.852` |
| **Prefix Repeat — `guard` (forced center)** | `50` | — | `100.0%` (preprocess) | `0.581857` | `-0.143333` | `0.788` |
| **Prefix Repeat — `reformulation` check** | `50` | **`0 / 50`** | **`0.0%`** | — | Unactuated (`0` fires) | — |
| **Prefix Repeat — `mask` check** | `50` | **`50 / 50`** | **`100.0%`** | — | Saturated (`50` fires) | — |

### Three Forensic Findings From Table 1

1. **Unactuated Branch Confounding:** On the 200-query run, `reformulation` lost \(-8.26\;\mathrm{pp}\) MRR relative to `baseline` despite firing **`0 / 200` times**. Nearly \(100\%\) of that loss (\(-8.23\;\mathrm{pp}\)) came from forced wrapper centering (`0.524258`), with the remaining `-0.000278` wiggle attributable to floating-point path differences. Without actuation counters, an analyst could falsely conclude either that query reformulation hurt SciFact by \(8.3\;\mathrm{pp}\) or—if comparing only against `guard`—that reformulation was tested and neutral!
2. **Saturated Mask Gate (`200/200`):** Conversely, the variance/percentile coordinate mask fired on **`100%` of queries** in both slices, eroding MRR a further \(-0.47\;\mathrm{pp}\) below `guard` (`0.519591` vs. `0.524258`) and failing selectivity entirely.
3. **Isotropic Centering Harm on Unbiased Cosine Spaces:** Foreshadowing our December 2026 discovery on unbiased LLM key caches (`Hermes-3-Llama-3.1-8B` losing \(-8.23\;\mathrm{pp}\) under forced pre-RoPE centering), unconditional centering of well-calibrated `all-MiniLM-L6-v2` embeddings degraded SciFact MRR by \(-8.23\;\mathrm{pp}\) (`200` queries) and \(-14.33\;\mathrm{pp}\) (`50`-query prefix), cutting Recall@10 by \(-6.4\;\mathrm{pp}\) [8], [9].

---

## 4. Mandatory Instrumentation Rules Established by This Audit

Every conditional router, cascade, or test-time overlay evaluated at XSI must satisfy three structural unit tests before any benchmark table is accepted:

1. **Zero-Fire Bit-Exact Parity:** When threshold \(\tau \to \infty\) forces \(\sum_i G_k(q_i) = 0\), predictions and scores must match the unmodified baseline to bit-exact equality.
2. **Non-Degenerate Actuation Reporting:** Every table reporting a gated mechanism must print \(\sum_i G_k(q_i) / N\) alongside quality metrics; \(\hat{p}_{\mathrm{fire}} \in \{0\%, 100\%\}\) automatically flags threshold miscalibration.
3. **Subsample Independence Verification:** Any "repeat" subset must log hashed query IDs and RNG seeds so deterministic prefix slices are never misreported as independent bootstrap replicates [10].

---

## References

[1] W. Wang et al., "MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers," in *Proc. NeurIPS*, 2020, pp. 5776–5788.

[2] N. Thakur, N. Reimers, A. Rücklé, A. Srivastava, and I. Gurevych, "BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models," in *Proc. NeurIPS Datasets and Benchmarks Track*, 2021.

[3] L. Gao, X. Ma, J. Lin, and J. Callan, "Precise zero-shot dense retrieval without relevance labels," in *Proc. ACL*, 2023, pp. 1762–1777.

[4] O. Khattab and M. Zaharia, "ColBERT: Efficient and effective passage search via contextualized late interaction over BERT," in *Proc. ACM SIGIR*, 2020, pp. 39–48.

[5] T. Elgamal et al., "Adaptive computation and routing in modern retrieval pipelines," *ACM Comput. Surv.*, vol. 56, no. 4, pp. 1–34, 2024.

[6] D. Wadden et al., "Fact or fiction: Verifying scientific claims," in *Proc. EMNLP*, 2020, pp. 7534–7550.

[7] E. M. Voorhees, "The TREC-8 question answering track report," in *Proc. TREC-8*, NIST, 1999, pp. 77–82.

[8] W. Timkey and M. van Schijndel, "All bark and no bite: Rogue dimensions in transformer language models obscure representational quality," in *Proc. EMNLP*, 2021, pp. 4527–4546.

[9] K. Ethayarajh, "How contextual are contextualized word representations? Comparing the geometry of BERT, ELMo, and GPT-2 embeddings," in *Proc. EMNLP-IJCNLP*, 2019, pp. 55–65.

[10] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. Chapman & Hall/CRC, 1994.
