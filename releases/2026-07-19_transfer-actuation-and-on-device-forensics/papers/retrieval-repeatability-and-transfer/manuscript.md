# When a Repeated In-Domain Retrieval Gain Fails Cross-Corpus Transfer: Multi-Campaign Teacher-Distillation Non-Promotion

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-03-06 to 2026-04-25 (`Cohort 2026-07-19`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-07-19_transfer-actuation-and-on-device-forensics`  
**Canonical Web Edition:** [https://usaxsi.com/research/papers/retrieval-repeatability-and-transfer/](https://usaxsi.com/research/papers/retrieval-repeatability-and-transfer/)  
**Source & Results Archive:** [https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-07-19_transfer-actuation-and-on-device-forensics](https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-07-19_transfer-actuation-and-on-device-forensics)

## Abstract

In iterative model-adaptation workflows, a candidate hyperparameter configuration that improves in-domain benchmark accuracy and reproduces cleanly on a second independent run is routinely promoted into production defaults. We document a two-month teacher-student embedding-refinement campaign (March–April 2026) demonstrating why in-domain repeatability is an insufficient promotion gate. Using `all-MiniLM-L6-v2` (\(d = 384\) [1]) distilled against a `sentence-transformers/all-mpnet-base-v2` teacher [2], an initial March 6, 2026 50-query-budget campaign produced an exact three-way tie (\(0.7553\)) across baseline, offline pretraining (\(171.7\text{--}216.3\;\mathrm{s}\)), and hybrid modes at teacher weights \(\alpha \in \{0.3, 0.5, 0.7\}\). Expanding to a 100-query, 5-cycle campaign on April 24–25, 2026 yielded sharp teacher-weight divergence against a \(0.6012\) MLP baseline: \(\alpha = 0.5\) and \(\alpha = 0.7\) collapsed to \(0.2961\) and \(0.2722\), whereas \(\alpha = 0.3\) rose to \(0.6239\) (\(+0.0226\)) and reproduced cleanly on a dedicated repeatability rerun (\(0.601228 \to 0.623871\)). However, auditing our generic multi-task script revealed it was evaluating a default matrix rather than the exact \(\alpha = 0.3\) candidate. Building a candidate-specific transfer gate and running the identical \(\alpha = 0.3\) configuration on NFCorpus [3] exposed an immediate cross-corpus regression (\(0.489323 \to 0.484713\), \(\Delta = -0.004609\); offline mode \(0.095638\)). Although the two-dataset arithmetic mean remained positive (\(+0.009017\)), our pre-specified per-task conjunction rule rejected preset promotion and halted further BEIR compute expenditure.

---

## 1. Introduction: The Pooled-Mean Promotion Trap

Post-training adaptation of compact dense-retrieval encoders via larger cross-encoder or bi-encoder teachers [1], [2], [4] faces a classic bias-variance trade-off: updates strong enough to reshape local neighborhood rankings on a source domain frequently distort distances on adjacent domains with noisier relevance distributions [3], [5]. In industrial ML pipelines, two subtle failure modes routinely mask this fragility:

1. **Generic vs. Candidate-Bound Transfer Harnesses:** Benchmark suites often maintain a canonical multi-task evaluation runner with hardcoded default configurations. If an engineer validates a new candidate locally and runs the generic multi-task suite without verifying exact parameter binding, auxiliary baseline outputs can be mistaken for candidate transfer evidence.
2. **Arithmetic-Mean Masking:** Averaging a large in-domain gain (\(+2.26\;\mathrm{pp}\) on clean scientific claims [6]) with a smaller out-of-domain loss (\(-0.46\;\mathrm{pp}\) on medical nutrition queries [7]) produces a positive macro-average (\(+0.90\;\mathrm{pp}\)) that hides per-corpus degradation.

This historical decision report traces our March 6 and April 25, 2026 weight-refinement campaigns, showing how strict candidate-bound transfer gating prevented a false promotion.

---

## 2. Campaign Formulation and Teacher-Weight Sensitivity

Let \(s_\theta(x) \in \mathbb{S}^{383}\) denote the adapted `all-MiniLM-L6-v2` student representation (with residual MLP adapter \(\theta\)) and \(t(x) \in \mathbb{S}^{767}\) denote the frozen `all-mpnet-base-v2` teacher representation [1], [2]. Across \(C = 5\) adaptation cycles with \(Q_{\mathrm{distill}} = 50\) distillation queries per cycle, \(E = 5\) epochs, and step size \(\eta = 0.01\), the hybrid objective blends self-supervised local structure retention with relational teacher-similarity alignment weighted by \(\alpha \in (0, 1)\) [4], [8]:

\[
\begin{aligned}
\mathcal{L}_{\mathrm{hybrid}}(\theta; \alpha) &= (1 - \alpha)\,\mathcal{L}_{\mathrm{self}}(\theta) \\
&\quad + \alpha\,\sum_{(q, d^+, d^-)} \Bigl(\bigl[\langle s_\theta(q), s_\theta(d^+)\rangle - \langle s_\theta(q), s_\theta(d^-)\rangle\bigr] - \bigl[\langle t(q), t(d^+)\rangle - \langle t(q), t(d^-)\rangle\bigr]\Bigr)^2.
\end{aligned}
\]

Under our pre-specified **conjunctive transfer gate**, a candidate configuration \(\theta^*(\alpha)\) earns promotion over the frozen preset \(\theta_0\) across evaluation tasks \(\mathcal{T} = \{\mathrm{SciFact}, \mathrm{NFCorpus}\}\) if and only if every constituent task is non-regressing and at least one task clears a positive repeatability margin:

\[
\mathrm{Promote}(\theta^*) \iff \Bigl(\min_{\tau \in \mathcal{T}} \Delta M_\tau(\theta^*) \ge 0\Bigr) \;\wedge\; \Bigl(\Delta M_{\mathrm{SciFact}}^{\mathrm{repeat}}(\theta^*) > 0\Bigr),
\]

explicitly rejecting pooled-mean rules \(\frac{1}{|\mathcal{T}|}\sum_{\tau \in \mathcal{T}} \Delta M_\tau > 0\) whenever any task regresses [3], [9].

---

## 3. Empirical Chronology: March Tie, April Bifurcation, and NFCorpus Failure

Table 1 summarizes every measured stage from March 6 through April 25, 2026.

| Campaign Stage & Date | Corpus & Query Budget | Mode / Teacher Weight \(\alpha\) | Stored Baseline Score | Stored Candidate Score | Delta (\(\Delta\)) & Wall Time | Gate Disposition |
|---|---|---|---:|---:|---|---|
| **Stage 1 (2026-03-06)** | SciFact (`50`-query budget) | Offline & Hybrid, \(\alpha = 0.3\) | `0.7553` | `0.7553` | `0.0000` (`171.7 s` offline) | Tie — no update |
| **Stage 1 (2026-03-06)** | SciFact (`50`-query budget) | Offline & Hybrid, \(\alpha = 0.5\) | `0.7553` | `0.7553` | `0.0000` (`216.3 s` offline) | Tie — no update |
| **Stage 1 (2026-03-06)** | SciFact (`50`-query budget) | Offline & Hybrid, \(\alpha = 0.7\) | `0.7553` | `0.7553` | `0.0000` (`194.2 s` offline) | Tie — no update |
| **Stage 2 (2026-04-25)** | SciFact (`100`-query, `5` cycles) | Hybrid MLP, \(\alpha = 0.3\) | `0.6012` | `0.6239` | `+0.0226` | **Local positive** |
| **Stage 2 (2026-04-25)** | SciFact (`100`-query, `5` cycles) | Hybrid MLP, \(\alpha = 0.5\) | `0.6012` | `0.2961` | `-0.3051` | **Collapsed** |
| **Stage 2 (2026-04-25)** | SciFact (`100`-query, `5` cycles) | Hybrid MLP, \(\alpha = 0.7\) | `0.6012` | `0.2722` | `-0.3290` | **Collapsed** |
| **Stage 3 (2026-04-25)** | SciFact Repeatability Rerun | Hybrid MLP, \(\alpha = 0.3\) | `0.601228` | `0.623871` | `+0.022643` | **Repeatability PASS** |
| **Stage 4 (2026-04-25)** | NFCorpus Transfer (`5/50/5`) | Offline Pretrain, \(\alpha = 0.3\) | `0.489323` | `0.095638` | `-0.393685` | **Severe collapse** |
| **Stage 4 (2026-04-25)** | NFCorpus Transfer (`5/50/5`) | Hybrid MLP, \(\alpha = 0.3\) | `0.489323` | `0.484713` | `-0.004609` | **Transfer FAIL** |
| **Two-Task Aggregate** | SciFact + NFCorpus Mean | Hybrid MLP, \(\alpha = 0.3\) | `0.545275` | `0.554292` | `+0.009017` (`1` win, `1` loss) | **WITHHOLD PROMOTION** |

### Key Diagnostic Observations

1. **Sharp Teacher-Weight Instability (\(\alpha \ge 0.5\)):** Under the 100-query multi-cycle schedule, increasing teacher weight from \(\alpha = 0.3\) to \(\alpha = 0.5\) plunged SciFact performance by more than \(50\%\) (\(0.6239 \to 0.2961\)), showing that aggressive relational teacher matching overwrites the student's pretrained metric geometry [5], [10].
2. **Catching the Unbound Generic Script:** Before running Stage 4, code audit of the repository's existing multi-task and BEIR runners discovered that neither script passed the specific \(\alpha = 0.3\) repeatability candidate configuration through to the distillation worker. Had we relied on generic runner outputs instead of authoring a dedicated candidate-bound transfer harness, the regression on NFCorpus would have gone undetected.
3. **Stopping Early Saved Downstream Compute:** Because the first corrected out-of-domain gate (`NFCorpus`) failed (\(-0.004609\) hybrid, and \(-0.393685\) pure offline), we immediately halted medium multi-task and 6-dataset BEIR expansion for that candidate rather than shopping for favorable corpora [9].

---

## 4. Scope Boundaries and Metric-Lineage Caveat

As documented in our subsequent July 2026 scorer-lineage audit, the historical distillation benchmark scorer shared the early retrieved-positive nDCG normalization defect prior to our binary all-qrels IDCG repair. Accordingly, the historical scores in Table 1 are preserved strictly as the **exact decision ledger** that governed our April 2026 non-promotion verdict—not as certified absolute effect-size estimates on BEIR. Both the candidate-binding audit and the conjunctive per-task stopping rule remain foundational practices across all XSI tuning engagements.

---

## References

[1] W. Wang et al., "MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers," in *Proc. NeurIPS*, 2020, pp. 5776–5788.

[2] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in *Proc. EMNLP-IJCNLP*, 2019, pp. 3982–3992.

[3] N. Thakur, N. Reimers, A. Rücklé, A. Srivastava, and I. Gurevych, "BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models," in *Proc. NeurIPS Datasets and Benchmarks Track*, 2021.

[4] G. Hinton, O. Vinyals, and J. Dean, "Distilling the knowledge in a neural network," *arXiv preprint arXiv:1503.02531*, 2015.

[5] W. Park, D. Kim, Y. Lu, and M. Cho, "Relational knowledge distillation," in *Proc. IEEE/CVF CVPR*, 2019, pp. 3967–3976.

[6] D. Wadden et al., "Fact or fiction: Verifying scientific claims," in *Proc. EMNLP*, 2020, pp. 7534–7550.

[7] V. Boteva, D. Gholipour, A. Sokolov, and S. Riezler, "A full-text learning to rank dataset for medical information retrieval," in *Proc. ECIR*, 2016, pp. 716–722.

[8] S. Hofstätter, S. Althammer, M. Schröder, M. Sertkan, and A. Hanbury, "Improving efficient neural ranking models with cross-architecture knowledge distillation," *arXiv preprint arXiv:2010.02666*, 2020.

[9] J. P. A. Ioannidis, "Why most published research findings are false," *PLoS Med.*, vol. 2, no. 8, e124, 2005.

[10] M. Kirkpatrick et al., "Overcoming catastrophic forgetting in neural networks," *Proc. Natl. Acad. Sci. USA*, vol. 114, no. 13, pp. 3521–3526, 2017.
