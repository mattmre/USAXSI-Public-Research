# An 81-Configuration Audit of Online Embedding Adaptation on SciFact: Zero Baseline Wins, High-Learning-Rate Collapse, and Mutable-Corpus Confounding

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-02-23 (`Cohort 2026-03-29`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-03-29_early-retrieval-and-forensic-conversion`  
**Canonical Web Edition:** [https://usaxsi.com/research/papers/embedding-adaptation-sweep-audit/](https://usaxsi.com/research/papers/embedding-adaptation-sweep-audit/)  
**Source & Results Archive:** [https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-03-29_early-retrieval-and-forensic-conversion](https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-03-29_early-retrieval-and-forensic-conversion)

## Abstract

Early self-correcting dense-retrieval systems often hypothesize that online adapter updates triggered by top-\(k\) similarity collisions can steadily improve retrieval accuracy without supervised relevance labels. We report a complete retrospective negative-result audit of an 81-configuration online embedding-adaptation grid conducted in February 2026 on MTEB SciFact (\(5{,}183\) documents, \(300\) queries, 768-dimensional `nomic-embed-text` representations [1], [2]). Crossing three learning rates \(\eta \in \{0.01, 0.10, 0.50\}\), three collision-count thresholds \(\tau \in \{1, 2, 3\}\), three Gaussian noise scales \(\sigma \in \{0.0, 0.05, 0.20\}\), and three epoch counts \(E \in \{5, 10, 20\}\) yielded **zero configurations out of 81** exceeding the unmodified baseline score of \(0.586686\): the strongest configuration reached \(0.586052\) (\(\Delta = -0.000634\), \(99.89\%\) retention), whereas **51 of 81 configurations (\(63.0\%\))** collapsed to a five-decimal-identical score of \(0.18696\). Subsequent instrumentation forensics uncovered two compounding evaluation defects in the historical harness: (i) mutable corpus-vector state carry-over across sequential grid cells, and (ii) a legacy nDCG@10 ideal-gain denominator normalized over retrieved positives rather than corpus-wide frozen relevance judgments [3], [4]. Rather than discarding this failed sweep, we document both the empirical phase transition at \(\eta \ge 0.10\) and the exact harness invariants—immutable corpus snapshots and hash-bound qrels lineage—that this negative result forced into all subsequent retrieval benchmarks.

---

## 1. Introduction and Historical Motivation

When dense bi-encoder retrieval indexes ingest domain-specialized scientific or legal documents, distinct passages frequently cluster inside narrow angular cones of the embedding hypersphere [5], [6]. In January and February 2026, our initial dense-retrieval prototype explored whether an unsupervised or weakly self-supervised multi-layer perceptron (MLP) residual adapter initialized near the identity transformation could separate recurring near-collision pairs online while serving queries. An exploratory manual run recorded in early January 2026 appeared to suggest a modest score movement on a subset check (\(0.5090 \to 0.5360\)), motivating a full factorial hyperparameter sweep to test whether online pair-separation updates genuinely improve ranking quality on a standard scientific claim-verification benchmark [1], [7].

Running the full \(3^4 = 81\)-cell factorial experiment in late February 2026 falsified the quality-improvement hypothesis cleanly. Across every tested combination of learning rate, collision-frequency threshold, regularizing noise, and epoch budget, online unsupervised pair separation acted at best as a near-identity regularizer at \(\eta = 0.01\) and triggered catastrophic representation collapse whenever \(\eta \ge 0.10\) or \(\tau \ge 2\). Even more importantly for our laboratory's subsequent methodology, post-hoc verification of why \(51\) distinct hyperparameter cells converged to \(0.18696\) exposed state-isolation and metric-normalization flaws in the early evaluation script itself [3], [8].

### Contributions of This Historical Audit

1. **Complete 81-Cell Factorial Negative Result:** We report the full hyperparameter marginal tables on SciFact (`nomic-embed-text`, \(d = 768\)), documenting \(0 / 81\) wins over the \(0.586686\) frozen baseline and characterizing the sharp breakdown boundary between \(\eta = 0.01\) and \(\eta = 0.10\).
2. **Destructive Interference Across Collision Thresholds:** Within the viable \(\eta = 0.01\) regime, expanding the targeted document-pair set by changing the frequency threshold yields a sharp drop from \(0.5805\) mean score (\(\tau = 1\)) to \(0.5133\) (\(\tau = 2\)) and \(0.2619\) (\(\tau = 3\)), illustrating multi-pair gradient interference in near-identity adapters [9], [10].
3. **Harness Forensics and Metric-Lineage Invariants:** We isolate two methodological defects discovered during retrospective verification—mutable between-cell index state and retrieved-set IDCG normalization—and formalize the immutable benchmark contract adopted across all later releases.

---

## 2. Experimental Formulation and Factorial Grid

Let \(E_0 : \mathcal{X} \to \mathbb{S}^{d-1}\) denote the frozen base encoder (`nomic-embed-text`, \(d = 768\) [2]) mapping documents \(x \in \mathcal{D}\) (\(|\mathcal{D}| = 5{,}183\)) and queries \(q \in \mathcal{Q}\) (\(|\mathcal{Q}| = 300\)) from MTEB SciFact [1], [7] onto the unit sphere. The online adaptation module applies a residual adapter \(f_\theta : \mathbb{R}^d \to \mathbb{R}^d\) followed by \(\ell_2\) normalization:

\[
\tilde{z}(x; \theta) = \frac{E_0(x) + f_\theta(E_0(x))}{\bigl\|E_0(x) + f_\theta(E_0(x))\bigr\|_2}, \qquad f_{\theta_0}(u) \approx 0.
\]

During simulated query traffic, candidate passages exceeding an upper similarity percentile (\(p = 85\)) accumulate co-collision counts \(c_{ij}\). Pairs crossing a threshold \(c_{ij} \ge \tau\) receive local contrastive repulsion updates over \(E\) epochs at step size \(\eta\), optionally regularized by isotropic Gaussian perturbation \(\epsilon \sim \mathcal{N}(0, \sigma^2 I_d)\) [6], [9]:

\[
\theta_{t+1} = \theta_t - \eta \, \nabla_\theta \mathcal{L}_{\mathrm{repulse}}\!\bigl(\tilde{z}(x_i) + \epsilon_i,\, \tilde{z}(x_j) + \epsilon_j\bigr).
\]

Table 1 specifies the complete \(3 \times 3 \times 3 \times 3 = 81\)-cell grid evaluated against the unmodified frozen baseline (\(0.586686\) on the historical nDCG@10 scorer).

| Hyperparameter | Symbol | Tested Levels | Grid Multiplicity | Intended Role |
|---|---|---|---:|---|
| Step size (learning rate) | \(\eta\) | \(0.01,\; 0.10,\; 0.50\) | \(3\) | Magnitude of online adapter weight updates |
| Collision-frequency gate | \(\tau\) | \(1,\; 2,\; 3\) | \(3\) | Selectivity of document pairs admitted to update batch |
| Perturbation scale | \(\sigma\) | \(0.0,\; 0.05,\; 0.20\) | \(3\) | Isotropic Gaussian smoothing during local updates |
| Update epochs per pass | \(E\) | \(5,\; 10,\; 20\) | \(3\) | Number of gradient passes over admitted collision pairs |

---

## 3. Empirical Results: Zero Baseline Wins and Phase Collapse

Across all \(81\) stored configurations, **not a single hyperparameter setting outperformed the frozen `nomic-embed-text` baseline (\(0.586686\))**. Table 2 lists the top ten configurations in descending order of historical nDCG@10. Every configuration retaining at least \(96.6\%\) of baseline performance shares \(\eta = 0.01\) and \(\tau = 1\).

| Rank | Stored nDCG@10 | Delta vs. Baseline (\(0.58669\)) | Baseline Retention | \(\eta\) | \(\tau\) | \(\sigma\) | \(E\) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `0.58669` | `0.00000` | `100.0%` | — | — | — | — |
| 1 | `0.58605` | `-0.00063` | `99.9%` | `0.01` | `1` | `0.20` | `5` |
| 2 | `0.58370` | `-0.00298` | `99.5%` | `0.01` | `1` | `0.05` | `5` |
| 3 | `0.58316` | `-0.00353` | `99.4%` | `0.01` | `1` | `0.00` | `5` |
| 4 | `0.58304` | `-0.00364` | `99.4%` | `0.01` | `1` | `0.00` | `20` |
| 5 | `0.58257` | `-0.00412` | `99.3%` | `0.01` | `1` | `0.05` | `20` |
| 6 | `0.58228` | `-0.00441` | `99.2%` | `0.01` | `1` | `0.05` | `10` |
| 7 | `0.57973` | `-0.00695` | `98.8%` | `0.01` | `1` | `0.20` | `10` |
| 8 | `0.57709` | `-0.00960` | `98.4%` | `0.01` | `1` | `0.00` | `10` |
| 9 | `0.56662` | `-0.02007` | `96.6%` | `0.01` | `1` | `0.20` | `20` |
| 10 | `0.55523` | `-0.03146` | `94.6%` | `0.01` | `2` | `0.05` | `20` |

### 3.1 Step-Size Breakdown and Degenerate Fixed-Score Clustering

Table 3 summarizes marginal outcomes stratified by learning rate \(\eta\), collision threshold \(\tau\) within the viable \(\eta = 0.01\) slice, noise scale \(\sigma\), and epoch budget \(E\). At \(\eta = 0.01\), the adapter remains close enough to the identity mapping to preserve \(99.4\%\text{--}99.9\%\) of baseline ranking quality when updates are restricted to \(\tau = 1\) and \(E = 5\) (mean \(0.5843\), standard deviation \(0.0013\)). Increasing \(E\) from \(5\) to \(20\) monotonically erodes mean performance (\(0.5843 \to 0.5797 \to 0.5774\)) and expands dispersion nearly sixfold (\(0.0013 \to 0.0076\)), confirming that extra unsupervised repulsion passes accumulate representation drift rather than useful geometric separation [5], [10].

| Stratum / Marginal Slice | Cell Count | Mean Stored Score | Best Stored Score | Observed Regime Behavior |
|---|---:|---:|---:|---|
| Step size \(\eta = 0.01\) (all \(\tau, \sigma, E\)) | `27` | `0.4519` | `0.5861` | Near-identity retention at \(\tau=1\); progressive drift at \(\tau \ge 2\) |
| Step size \(\eta = 0.10\) (all \(\tau, \sigma, E\)) | `27` | `0.1666` | `0.1870` | \(24/27\) cells at `0.18696`; \(3/27\) (\(\sigma=0, \tau=1\)) below `0.005` |
| Step size \(\eta = 0.50\) (all \(\tau, \sigma, E\)) | `27` | `0.1870` | `0.1870` | \(27/27\) cells locked at `0.18696` |
| Viable slice \(\eta = 0.01,\; \tau = 1\) | `9` | `0.5805` | `0.5861` | Minimal targeted pair updates; zero baseline wins |
| Viable slice \(\eta = 0.01,\; \tau = 2\) | `9` | `0.5133` | `0.5552` | Moderate multi-pair interference (\(-12.5\%\) mean vs. baseline) |
| Viable slice \(\eta = 0.01,\; \tau = 3\) | `9` | `0.2619` | `0.4118` | Severe destructive interference (\(-55.4\%\) mean vs. baseline) |
| Safe-slice epochs \(E = 5\) (\(\eta=0.01, \tau=1\)) | `3` | `0.5843` | `0.5861` | Lowest drift (\(\mathrm{SD} = 0.0013\)) |
| Safe-slice epochs \(E = 20\) (\(\eta=0.01, \tau=1\)) | `3` | `0.5774` | `0.5830` | Accumulated drift (\(\mathrm{SD} = 0.0076\)) |

At \(\eta \ge 0.10\), updates immediately destroy the pretrained cosine geometry: **all 27 cells at \(\eta = 0.50\) and 24 of 27 cells at \(\eta = 0.10\) (\(51 / 81 = 63.0\%\) overall) recorded the exact five-decimal value \(0.18696\)**, while the remaining three unregularized cells (\(\eta = 0.10, \sigma = 0.0, \tau = 1\)) fell below \(0.005\).

---

## 4. Retrospective Harness Forensics: Why Evaluation Design Mattered

During our July 2026 metric-lineage audit of early retrieval artifacts, re-inspecting the February sweep runner revealed two structural defects that every empirical retrieval practitioner should check against:

1. **Mutable Resident-Index Carry-Over:** Rather than instantiating a fresh read-only copy of the \(5{,}183\) corpus vectors before each of the \(81\) hyperparameter cells, the sequential sweep driver reused a mutable vector collection across loop iterations. Consequently, while the saved table faithfully records what the historical run emitted—and unambiguously shows that no cell beat the initial baseline—sequential cells were not statistically independent draws, preventing valid ANOVA variance-share attribution across the raw 81-row table.
2. **Retrieved-Positive IDCG Truncation:** Standard normalized discounted cumulative gain at cutoff \(k = 10\) divides observed \(\mathrm{DCG}@10\) by the corpus-wide ideal gain \(\mathrm{IDCG}_{\mathrm{all}}@10\) computed over all ground-truth relevant documents in the frozen qrels [3], [4], [8]:
   \[
   \mathrm{nDCG}_{\mathrm{exact}}@10(q) = \frac{\sum_{r=1}^{10} \frac{\mathbb{I}[y_{q, d_r} > 0]}{\log_2(r + 1)}}{\sum_{r=1}^{\min(10,\, |R_q|)} \frac{1}{\log_2(r + 1)}}, \qquad R_q = \{d \in \mathcal{D} : y_{q,d} > 0\}.
   \]
   The early February scorer instead computed the denominator over positives present inside the retrieved candidate window. Under rank degradation, shrinking the denominator inflates degenerate scores upward, explaining why collapsed projections settled near an elevated plateau (\(0.18696\)) rather than near the uniform-random floor (\(< 0.01\)).

---

## 5. Scope Boundaries and Enduring Engineering Lessons

**What this historical study does not show:** Because the sequential runner mutated corpus state across cells and used retrieved-window IDCG normalization, the marginal percentages in the original February analysis cannot be cited as unbiased causal variance decompositions, nor does the January manual log (\(0.5090 \to 0.5360\), whose bound qrels and rankings were unretained) constitute a reproducible gain.

**What this negative result permanently changed:** This 81-configuration failure terminated unsupervised label-free online pair repulsion as a default quality-enhancing strategy and established three mandatory invariants across our subsequent retrieval program [11]: (i) **copy-on-write immutable corpus snapshots** per experimental arm; (ii) **SHA-256 content-bound qrels and corpus-wide binary IDCG@10**; and (iii) **strict fast-path non-interference gates** requiring any online guard to default to exact zero-mutation pass-through on clean traffic.

---

## References

[1] N. Thakur, N. Reimers, A. Rücklé, A. Srivastava, and I. Gurevych, "BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models," in *Proc. NeurIPS Datasets and Benchmarks Track*, 2021.

[2] Z. Nussbaum, J. X. Morris, B. Duderstadt, and A. Mulyar, "Nomic Embed: Training a reproducible long context text embedder," *arXiv preprint arXiv:2402.01613*, 2024.

[3] K. Järvelin and J. Kekäläinen, "Cumulated gain-based evaluation of IR techniques," *ACM Trans. Inf. Syst.*, vol. 20, no. 4, pp. 422–446, 2002.

[4] C. Buckley and E. M. Voorhees, "Retrieval evaluation with incomplete information," in *Proc. ACM SIGIR*, 2004, pp. 25–32.

[5] T. Wang and P. Isola, "Understanding contrastive representation learning through alignment and uniformity on the hypersphere," in *Proc. ICML*, 2020, pp. 9929–9939.

[6] V. Karpukhin et al., "Dense passage retrieval for open-domain question answering," in *Proc. EMNLP*, 2020, pp. 6769–6781.

[7] D. Wadden et al., "Fact or fiction: Verifying scientific claims," in *Proc. EMNLP*, 2020, pp. 7534–7550.

[8] N. Muennighoff, N. Tazi, L. Magne, and N. Reimers, "MTEB: Massive text embedding benchmark," in *Proc. EACL*, 2023, pp. 2014–2037.

[9] N. Houlsby et al., "Parameter-efficient transfer learning for NLP," in *Proc. ICML*, 2019, pp. 2790–2799.

[10] M. Kirkpatrick et al., "Overcoming catastrophic forgetting in neural networks," *Proc. Natl. Acad. Sci. USA*, vol. 114, no. 13, pp. 3521–3526, 2017.

[11] Y. Shen, Y. Xiong, W. Xia, and S. Soatto, "Towards backward-compatible representation learning," in *Proc. IEEE/CVF CVPR*, 2020, pp. 6368–6377.
