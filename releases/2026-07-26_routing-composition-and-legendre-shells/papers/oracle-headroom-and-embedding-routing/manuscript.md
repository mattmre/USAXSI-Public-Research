# Why Ex-Post Oracle Headroom Did Not Yield a Deployable Embedding Router Across 720 Cross-Corpus Conversion Observations

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-07-23 (`Cohort 2026-07-26`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-07-26_routing-composition-and-legendre-shells`  
**Canonical Web Edition:** [https://usaxsi.com/research/papers/oracle-headroom-and-embedding-routing/](https://usaxsi.com/research/papers/oracle-headroom-and-embedding-routing/)  
**Source & Results Archive:** [https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-07-26_routing-composition-and-legendre-shells](https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-07-26_routing-composition-and-legendre-shells)

## Abstract

During versioned encoder upgrades in dense-retrieval indexes, queries arrive in a new embedding space while the resident document collection remains encoded in an older space [1], [2]. Practitioners face two asymmetric compatibility routes prior to full re-indexing: transforming the incoming query backward into the legacy index space, or searching a forward-converted projection of the legacy document vectors. Across four BEIR corpora (`ArguAna`, `FiQA2018`, `NFCorpus`, and `SciFact` [3]) crossed with three target encoder families (\(720\) query-block observations across \(240\) independent dataset-query groups in \(12\) structural cells), we evaluated whether a label-free per-query router can exploit route complementarity. On exact corpus-wide binary nDCG@10 [4], unconverted cross-space search collapsed to \(0.008544\) against a native-new ceiling of \(0.651793\). Materialized forward document conversion achieved \(0.528364\), a document-fitted reverse proxy achieved \(0.460307\), and the retrospective per-query maximum \(\max(Y^{\mathrm{rev}}, Y^{\mathrm{fwd}})\) reached \(0.571265\)—an apparent ex-post oracle headroom of **\(+0.042901\)** (\(275\) forward wins, \(150\) reverse wins, \(295\) ties). Despite positive ex-post headroom in all \(12/12\) cells (\(0.013813\text{--}0.078409\)), **zero deployable routing policies survived group-disjoint evaluation**: logistic routing yielded exact \(0.000000\) lift under both leave-dataset-family-out and crossed transition/query splits, while 5-nearest-neighbor routing regressed to \(-0.001561\) and \(-0.001754\). Furthermore, cost-stage auditing revealed that **\(19\) of \(21\) candidate routing features required dual resident-corpus probes**, defeating single-search routing economics, and the reverse map suffered from document-to-query role mismatch. We retired the router family and locked the dataset permanently against confirmatory reuse.

---

## 1. Introduction: The Ex-Post Oracle Mirage in Model Routing

Whenever two inference or retrieval pathways exhibit imperfect correlation across inputs, computing the pointwise maximum \(\mathbb{E}[\max(Y^{(A)}, Y^{(B)})] - \max(\mathbb{E}[Y^{(A)}], \mathbb{E}[Y^{(B)}])\) almost always yields an enticing positive gap [5], [6]. In representation-compatible retrieval [1], [2], [7], [8], that gap arises between:

- **Reverse Query Projection (\(A_r\)):** Mapping a new-encoder query vector backward into the resident legacy vector space with zero index writes; and
- **Forward Document Projection (\(A_f\)):** Transforming legacy document vectors into the target encoder space via an anchor-fitted linear bridge.

In July 2026, we executed a corrected, hash-bound 12-cell cross-corpus study to test a precise operational question: *Can a frozen, label-free, single-search router \(A_\pi\) beat the better fixed direction \(A_g\) by at least \(\delta_{\mathrm{min}} = +0.005\) binary nDCG@10 on unseen dataset and encoder-transition families?* Testing that question under strict independence-group blocking and feature-cost auditing exposed three fatal flaws that any ex-post oracle summary hides.

---

## 2. Formal Estimand, Binary Metric Lineage, and Structural Splits

Let \(D_R\) denote the set of four evaluation datasets (`ArguAna`, `FiQA2018`, `NFCorpus`, `SciFact` [3]) and let \(T_R\) denote three distinct target encoder-transition families (\(|D_R| \times |T_R| = 12\) structural cells, \(20\) queries per dataset \(\implies 240\) independent query groups and \(720\) paired observations). For query \(q\) in cell \((d, t)\), binary relevance is \(y_{q,x} = \mathbb{I}[\mathrm{qrel}(q, x) > 0]\), and exact binary nDCG@10 normalizes top-10 discounted gain against the corpus-wide positive population \(R_q = \{x \in \mathcal{D}_d : y_{q,x} = 1\}\) with canonical document-ID tie-breaking [4]:

\[
Y_{dtq}^{(s)} = \frac{\sum_{i=1}^{10} \frac{y_{q,\,x_i^{(s)}}}{\log_2(i + 1)}}{\sum_{i=1}^{\min(10,\,|R_q|)} \frac{1}{\log_2(i + 1)}}, \qquad \Delta(\pi) = \frac{1}{|D_R|\,|T_R|}\sum_{d \in D_R}\sum_{t \in T_R}\frac{1}{n_{dt}}\sum_{q=1}^{n_{dt}}\Bigl(Y_{dtq}^{(A_\pi)} - Y_{dtq}^{(A_g)}\Bigr).
\]

A routing policy \(A_\pi\) is deemed viable only if it clears **both** statistical superiority (\(H_0 : \Delta \le 0\) rejected) and practical significance (\(\widehat{\Delta} \ge 0.005\)) across two group-disjoint cross-validation geometries that couple repeated views of the same query across transitions: (i) **leave-dataset-family-out**, and (ii) **crossed transition \(\times\) query-group folds**.

---

## 3. Empirical Results: Positive Ex-Post Headroom, Zero Surviving Routers

Table 1 reports the exact 12-cell macro-averaged binary nDCG@10 across all five reference strategies.

| Retrieval Compatibility Strategy | Symbol | Mean Binary nDCG@10 (`N = 720`, `240` groups) | Win / Tie Breakdown & Operational Role |
|---|---|---:|---|
| Unconverted cross-encoder mismatch | \(A_{\mathrm{raw}}\) | `0.008544128231` | Catastrophic zero-bridge failure floor |
| Document-fitted reverse proxy | \(A_r\) | `0.460306747309` | Won `150 / 720` rows (`20.8%`) |
| Materialized forward document bridge | \(A_f\) | `0.528363905261` | Won `275 / 720` rows (`38.2%`); `295` exact ties (`41.0%`) |
| **Ex-post per-query maximum (oracle)** | \(A_o\) | **`0.571264636826`** | **`+0.042900731565`** over \(A_f\) (positive in `12/12` cells: `0.0138`–`0.0784`) |
| Native target-space full re-embedding | \(A_n\) | `0.651793476970` | Full re-indexing upper-bound reference |

At first glance, an ex-post choice-regret envelope of \(+4.29\;\mathrm{pp}\) binary nDCG@10 across all twelve dataset-transition blocks looks highly promising. Table 2 shows what happened when actual out-of-fold policies attempted to predict the winning route.

| Candidate Router & Structural Partition | Mean Lift \(\widehat{\Delta}\) vs. Fold-Fixed Route \(A_g\) | One-Sided 95% Lower Confidence Bound | Non-Abstained Route Coverage | Disposition |
|---|---:|---:|---:|---|
| **Logistic Router** — Leave dataset family out | `0.000000000000` | `0.000000000000` | `0.000000` (`0.0%`) | **FAIL** (collapses to fixed fallback) |
| **Logistic Router** — Crossed transition/query fold | `0.000000000000` | `0.000000000000` | `0.019444` (`1.9%`) | **FAIL** (zero lift) |
| **5-NN Router** — Leave dataset family out | `-0.001560515325` | `-0.007684386566` | `0.520833` (`52.1%`) | **FAIL** (net regression) |
| **5-NN Router** — Crossed transition/query fold | `-0.001753665104` | `-0.012838525276` | `0.490278` (`49.0%`) | **FAIL** (net regression) |

---

## 4. Three Independent Protocol Cuts Uncovered by the Audit

Beyond the empirical failure in Table 2, rigorous pre-registration auditing exposed two structural defects that invalidated the candidate feature family independently of classifier tuning:

1. **Dual-Read Cost Violation (`19 / 21` Features):** A router whose purpose is to pick *one* index search cannot compute features that require executing *both* searches first! Auditing the 21 label-free candidate features revealed that **19 of 21** inspected resident-corpus similarity distributions, top-\(k\) score gaps, or cross-route rank overlaps (`dual_search_probe` cost class). Only two features—round-trip query-cycle reconstruction error and reverse-projected query norm ratio—were genuinely `zero_search` pre-retrieval observables, and neither predicted route dominance out-of-domain.
2. **Document-to-Query Asymmetric Role Mismatch:** Bi-encoder query and document towers occupy systematically shifted cones in \(\mathbb{R}^d\) [9], [10]. Fitting an orthogonal or ridge alignment matrix exclusively on paired document anchors \((E_{\mathrm{old}}(d), E_{\mathrm{new}}(d))\) and applying it directly to incoming queries \(E_{\mathrm{new}}(q)\) creates an unvalidated reverse proxy rather than a true query-space bridge, explaining \(A_r\)'s \(-6.81\;\mathrm{pp}\) deficit behind \(A_f\).
3. **Permanent Method-Development Quarantine:** In accordance with strict confirmatory hygiene [11], all 12 blocks and 240 query groups inspected during this failure analysis were permanently locked as development-only artifacts so no subsequent feature revision could overfit and re-claim confirmatory significance on the same queries.

---

## References

[1] Y. Shen, Y. Xiong, W. Xia, and S. Soatto, "Towards backward-compatible representation learning," in *Proc. IEEE/CVF CVPR*, 2020, pp. 6368–6377.

[2] V. Ramanujan, P. K. A. Vasu, A. Farhadi, O. Tuzel, and H. Pouransari, "Forward compatible training for large-scale embedding retrieval systems," in *Proc. IEEE/CVF CVPR*, 2022, pp. 19386–19395.

[3] N. Thakur, N. Reimers, A. Rücklé, A. Srivastava, and I. Gurevych, "BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models," in *Proc. NeurIPS Datasets and Benchmarks Track*, 2021.

[4] K. Järvelin and J. Kekäläinen, "Cumulated gain-based evaluation of IR techniques," *ACM Trans. Inf. Syst.*, vol. 20, no. 4, pp. 422–446, 2002.

[5] L. Chen, M. Zaharia, and J. Zou, "FrugalGPT: How to use large language models while reducing cost and improving performance," *Trans. Mach. Learn. Res.*, 2024.

[6] I. Ong et al., "RouteLLM: Learning to route LLMs with preference data," *arXiv preprint arXiv:2406.18665*, 2024.

[7] K. Jaeckle, F. Faghri, A. Farhadi, O. Tuzel, and H. Pouransari, "FastFill: Efficient compatible model update," in *Proc. ICLR*, 2023.

[8] S. Zhang et al., "BC-Aligner: Backward-compatible representation alignment via post-hoc linear transformations," *arXiv preprint arXiv:2206.03040*, 2022.

[9] V. Karpukhin et al., "Dense passage retrieval for open-domain question answering," in *Proc. EMNLP*, 2020, pp. 6769–6781.

[10] W. Liang, Y. Zhang, Y. Kwon, S. Yeung, and J. Zou, "Mind the gap: Understanding the modality gap in multi-modal contrastive representation learning," in *Proc. NeurIPS*, 2022, pp. 17612–17625.

[11] B. A. Nosek, C. R. Ebersole, A. C. DeHaven, and D. T. Mellor, "The preregistration revolution," *Proc. Natl. Acad. Sci. USA*, vol. 115, no. 11, pp. 2600–2606, 2018.
