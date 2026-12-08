# Hybrid Teacher Distillation with Homeostatic Correction for Adaptive Retrieval

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-08-26 (`Cohort 2026-08-26`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-08-26_dense-retrieval-and-evidence-substrates`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/hybrid-teacher-distillation/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research

## A protocol-first formulation of teacher guidance, collision-directed repair, and retention-gated embedding updates

## Abstract

Dense retrieval systems are usually evaluated as static encoders, yet deployed representations encounter non-stationary corpora, changing query distributions, model upgrades, and localized retrieval failures. Conventional knowledge distillation can transfer a teacher's representation into a student, but teacher imitation alone does not specify which local failures should be corrected, how much old behavior should be retained, or when an update should be rejected. We formulate **hybrid teacher distillation with homeostatic correction** as a bounded adapter-learning problem for retrieval embeddings. For a candidate item, a homeostatic target moves its current representation away from the centroid of observed collision vectors; a teacher target supplies an external semantic reference; and a mixing coefficient interpolates the two on the unit sphere. A proposed retention term and held-out promotion gate separate target construction from authorization to deploy the resulting adapter.

The USA Nexus Super Intelligence (XSI) repository contains an operational prototype of three target modes—homeostatic-only, teacher-only, and hybrid—together with normalized target interpolation, optional teacher-to-student dimension projection, checkpointed adapter training, fallbacks, and a comparative benchmark harness. In fresh local verification in the reference implementation, 97 teacher-distillation and benchmark unit tests and 18 homeostatic-target tests passed. Those tests establish software behavior, not retrieval efficacy. Historical local benchmark files exist outside version control, but their provenance is insufficient for a publication claim and their displayed modes do not separate on the recorded small SciFact run. We therefore report no positive performance result.

We specify a falsifiable, leakage-resistant evaluation in which teacher weight, homeostatic correction, explicit retention, and promotion veto are ablated independently. The primary question is not whether teacher guidance can reduce training loss, but whether a hybrid update improves held-out retrieval after correction while remaining non-inferior on a frozen retention set, surviving quantization, and justifying its computational cost. The paper contributes a precise formulation, an audit of the current implementation boundary, and a confirmatory protocol capable of rejecting the proposal.

**Keywords:** knowledge distillation; dense retrieval; continual learning; representation drift; catastrophic forgetting; embedding compatibility; homeostatic correction; adapter learning; selective deployment; reproducibility

---

## 1. Introduction

Vector retrieval couples an encoder to a resident corpus index. This coupling makes representation change unusually consequential: changing a document embedding can alter neighborhoods, rank order, and collision structure even when pointwise alignment to a target improves. Sentence-level dual encoders make large-scale semantic search practical [1], but broad evaluations show that embedding quality is task- and domain-dependent rather than governed by one universal winner [2,3]. A correction mechanism for a live or repeatedly evaluated index therefore faces two objectives that are easy to conflate. It must improve behavior on newly observed failure cases, and it must preserve behavior that was already acceptable.

Knowledge distillation supplies a natural external reference. The classical formulation trains a student to match information carried by a teacher's softened outputs [4]. Later work established that distillation is not limited to model compression: equally parameterized students can benefit from teacher supervision [5], and embedding-specific systems have distilled richer interaction functions into efficient dense retrievers [6] or compressed multilingual sentence encoders [7]. These findings motivate teacher-guided retrieval adaptation, but do not by themselves solve continual correction. A teacher can be wrong in the target domain; a locally improving update can disrupt unrelated neighborhoods; and a low training loss can coexist with degraded held-out ranking.

Continual-learning research frames the underlying tension as stability versus plasticity. Learning without Forgetting preserves responses of an earlier model while learning a new task [8]. Elastic Weight Consolidation and Synaptic Intelligence penalize changes judged important to earlier tasks [9,10]. These methods differ in mechanism, but they share a crucial lesson: acquisition and retention must be measured separately. Recent self-distillation work likewise studies on-policy distillation as a way to acquire new skills while reducing forgetting [11]. Our proposal applies this separation to retrieval-space correction. Teacher guidance is a candidate plasticity signal; a homeostatic target is a local geometric correction signal; and frozen retention evaluation is an external veto, not another training statistic.

The term **homeostatic** is used operationally here, not as a biological equivalence claim. The implemented rule detects repeated collision-associated vectors, computes their centroid, and proposes a normalized displacement away from that centroid. It is therefore best understood as collision-directed geometric repulsion. It does not estimate biological homeostasis, guarantee global neighborhood preservation, or infer causal irrelevance from similarity alone. The name is retained because it captures the intended control-loop role: observed instability produces a bounded corrective target, followed by evaluation against a stable reference.

This paper makes four contributions.

1. It formalizes hybrid target construction as normalized interpolation between a collision-directed target and a teacher target, including the degenerate cases that recover homeostatic-only and teacher-only training.
2. It distinguishes the implemented mechanism from a stronger research protocol. In particular, the current default training path lacks an explicit anchor-retention loss and does not make held-out non-inferiority a mandatory promotion condition.
3. It records reproducible software evidence without converting unit tests, code surfaces, or ignored local artifacts into claims of retrieval improvement.
4. It preregisters a confirmatory study with matched controls, frozen selection and report partitions, retention and quantization gates, cost accounting, and explicit failure conditions.

The resulting claim is deliberately narrow. We do **not** claim that hybrid distillation improves end-to-end retrieval, that a particular teacher weight is optimal, that collision repulsion identifies the correct semantic direction, or that an adapter can be safely updated online. We claim only that the mechanism is coherent enough to implement and falsify, and that the repository contains much—but not all—of the machinery required to run that test.

## 2. Related work

### 2.1 Knowledge distillation

Hinton, Vinyals, and Dean introduced the modern neural knowledge-distillation formulation in which a compact student learns from the softened class distribution of a teacher or ensemble [4]. The central benefit is that teacher outputs convey structure beyond hard labels. FitNets extended transfer to intermediate representations through teacher hints [12], while Born-Again Neural Networks showed that distillation may regularize or reshape learning even when teacher and student have equal capacity [5]. These works motivate a teacher target as a rich supervisory signal, but their principal settings are supervised prediction rather than repeated geometric repair of an indexed representation.

Distillation has also been adapted directly to embedding systems. Lin, Yang, and Lin transfer a ColBERT teacher's late-interaction behavior into dot-product dense retrieval while exploiting in-batch negatives [6]. Mao and Nakagawa use distillation to build lightweight language-agnostic sentence embeddings [7]. These systems emphasize rank structure, negative sampling, or cross-lingual alignment. They support the premise that embedding teachers can be useful, while also underscoring a weakness in simple pointwise interpolation: matching individual vectors does not necessarily preserve the relative ranking relations on which retrieval depends.

The proposal here differs in its trigger and authorization boundary. It does not distill the whole corpus unconditionally. Instead, a correction log identifies a subset associated with repeated collisions; those candidates receive homeostatic and teacher targets; and a future promotion gate must establish benefit on held-out retrieval while preserving a frozen reference. The teacher is therefore one signal in a correction controller, not an unquestioned ground truth.

### 2.2 Continual learning and retention

Learning without Forgetting uses the original network's outputs on new-task data to constrain adaptation in the absence of old training examples [8]. Elastic Weight Consolidation estimates parameter importance through a Fisher-information approximation and slows changes to parameters important to prior tasks [9]. Synaptic Intelligence accumulates an online importance measure based on each parameter's contribution to loss reduction [10]. Memory Aware Synapses provides another parameter-importance route based on sensitivity of the learned function [13]. Although these techniques operate at the parameter or output level, they establish appropriate controls for the present work: a new correction should be scored against old behavior, and retention protection should be ablated rather than assumed.

Our homeostatic target is not equivalent to these regularizers. It changes the desired output geometry for selected examples, whereas EWC and related methods constrain parameter movement. A complete system can combine them: target interpolation specifies *where* selected embeddings should move, while a retention objective specifies *which previously valid relations must not be lost*. This distinction motivates the explicit two-term objective in Section 3.4.

### 2.3 Representation compatibility and index migration

Backward-Compatible Training formalizes an embedding-update regime in which new query representations remain comparable to an existing gallery, avoiding immediate re-indexing [14]. Forward-Compatible Training stores side information intended to facilitate future model upgrades [15]. These works are close operational adjacencies because they treat the index as part of the model contract. They also caution against using teacher alignment as a proxy for deployability: Shen et al. explicitly distinguish ordinary knowledge distillation from inference-time embedding compatibility [14].

Hybrid homeostatic distillation does not automatically provide backward or forward compatibility. If the adapter mutates stored document vectors, then compatibility depends on the encoder roles, metric, normalization, dimension, index identity, and update completeness. If only query vectors are adapted, mixed-space comparisons require separate validation. We therefore include wrong-space execution checks and old/new cross-space baselines in the proposed study.

### 2.4 Evaluation for dense retrieval

BEIR demonstrates substantial variation in zero-shot retrieval behavior across domains and architectures [3]. MTEB broadens embedding evaluation across retrieval, reranking, similarity, clustering, classification, and other tasks, finding no universally dominant method [2]. These results argue against selecting a teacher weight on a single development set and reporting it as general. Our protocol uses multiple dataset families, separates hyperparameter selection from final reporting, and treats nDCG@10 as a primary ranking endpoint rather than an intrinsic alignment score. Sentence-embedding cosine alignment remains diagnostic only.

### 2.5 Self-distillation and continual acquisition

Self-Distillation Fine-Tuning uses a demonstration-conditioned model as an on-policy teacher and reports improved acquisition-retention trade-offs over supervised fine-tuning in sequential foundation-model experiments [11]. It is conceptually adjacent but mechanically different from this work. Our current teacher is an external sentence encoder (or ensemble), the student update is an adapter over retrieval vectors, the corrective signal includes collision geometry, and the authoritative endpoint is retrieval under a fixed index contract. The SDFT result therefore motivates the broad question but does not validate the present mechanism.

## 3. Formal formulation

### 3.1 Retrieval state

Let a corpus be \(\mathcal{D}=\{d_j\}_{j=1}^{N}\), queries be \(\mathcal{Q}\), and relevance judgments be \(R(q,d)\). A base encoder \(f_0\) maps text into \(\mathbb{R}^{p}\). Unless stated otherwise, vectors are normalized and ranked by cosine similarity:

\[
s(q,d)=\left\langle \bar f(q),\bar f(d)\right\rangle,
\qquad \bar v = v/\max(\lVert v\rVert_2,\varepsilon).
\]

The trainable student is a lightweight adapter \(g_{\theta}:\mathbb{R}^{p}\rightarrow\mathbb{R}^{p}\) initialized near the identity. This paper does not require mutation of the base encoder. For item \(i\), define its current student-space vector as

\[
x_i = \overline{g_{\theta_0}(f_0(s_i))}.
\]

The correction system records a multiset \(C_i=\{c_{i1},\ldots,c_{im_i}\}\) of vectors associated with observed collisions for item \(i\). The present implementation selects candidates only after a frequency threshold. This is a trigger heuristic, not proof that every member of \(C_i\) is an irrelevant neighbor.

### 3.2 Homeostatic correction target

For non-empty \(C_i\), let

\[
\mu_i = \frac{1}{m_i}\sum_{k=1}^{m_i} c_{ik},
\qquad
r_i = x_i-\mu_i.
\]

Given a push magnitude \(\rho\geq 0\), the implemented homeostatic target is

\[
h_i = \overline{x_i + \rho\frac{r_i}{\max(\lVert r_i\rVert_2,\varepsilon)}}.
\tag{1}
\]

The code contains deterministic guards for \(\lVert r_i\rVert\approx 0\) and zero-vector inputs. Equation (1) makes the local intent explicit: move away from the observed collision centroid while remaining on the unit sphere. It does not account for relevance labels, local density anisotropy, or manifold curvature. Those omissions motivate the oracle and geometry controls in Section 6.

### 3.3 Teacher target and dimension projection

Let \(f_T\) be a frozen teacher encoder producing \(p_T\)-dimensional vectors. If \(p_T\neq p\), a projection \(P_{\phi}:\mathbb{R}^{p_T}\rightarrow\mathbb{R}^{p}\) is required. Define

\[
t_i = \overline{P_{\phi}(f_T(s_i))}.
\tag{2}
\]

When dimensions match, \(P_{\phi}\) may be the identity. The repository's current helper can instantiate a linear or shallow nonlinear projection, initialized near identity where possible. A projection trained on the same examples used for report evaluation would leak outcome-specific information. It must therefore be trained only on the training partition and frozen before selection and report evaluation.

### 3.4 Hybrid target and training objective

For teacher weight \(\alpha\in[0,1]\), define the hybrid target

\[
y_i(\alpha)=\overline{(1-\alpha)h_i + \alpha t_i}.
\tag{3}
\]

Thus \(\alpha=0\) recovers homeostatic-only correction and \(\alpha=1\) recovers teacher-only targeting. Normalization after interpolation is essential because a Euclidean convex combination of unit vectors generally lies inside the sphere. Equation (3) is implemented in the hybrid path, although the helper's lower-level function names its first argument `current_embeddings`; in the engine hybrid path those inputs are the already computed homeostatic targets.

The current default adapter objective is pointwise mean squared error between \(g_{\theta}(x_i)\) and \(y_i\), with optional alternative contrastive loss surfaces elsewhere in the repository. A publication-grade protocol should use an explicit retention bank \(A\) of frozen anchor items that are disjoint from correction candidates. We propose

\[
\mathcal{L}(\theta,\phi)=
\underbrace{\frac{1}{|B|}\sum_{i\in B}\ell_{\mathrm{corr}}
(g_{\theta}(x_i),y_i(\alpha))}_{\text{correction}}
+\lambda_{\mathrm{ret}}
\underbrace{\frac{1}{|A|}\sum_{a\in A}\ell_{\mathrm{ret}}
(g_{\theta}(x_a),x_a)}_{\text{retention}}
+\lambda_{\mathrm{reg}}\Omega(\theta,\phi).
\tag{4}
\]

For pointwise experiments, \(\ell_{\mathrm{corr}}=1-\cos(\cdot,\cdot)\). For rank-aware experiments, the primary candidate uses an in-batch contrastive objective over relevant pairs and controlled hard negatives. Retention must include both vector drift and ranking retention because small vector changes can reorder dense neighborhoods. \(\Omega\) limits adapter or projection magnitude. The confirmatory factorial varies \(\alpha\) and the presence of the retention term rather than bundling them.

### 3.5 Promotion as a decision rule

Minimizing (4) does not authorize deployment. Let \(M_{\mathrm{corr}}\) be held-out retrieval utility on correction-domain queries, \(M_{\mathrm{ret}}\) utility on a frozen retention set, \(M_{\mathrm{q}}\) utility after target quantization, and \(C\) measured computational cost. For candidate \(a\) and unchanged baseline \(b\), promotion is allowed only if all preregistered conditions hold:

\[
\mathrm{LCB}_{95}\big[M_{\mathrm{corr}}(a)-M_{\mathrm{corr}}(b)\big] > 0,
\tag{5}
\]

\[
\mathrm{LCB}_{95}\big[M_{\mathrm{ret}}(a)-M_{\mathrm{ret}}(b)\big] > -\delta_{\mathrm{ret}},
\tag{6}
\]

\[
M_{\mathrm{q}}(a)-M_{\mathrm{q}}(a_{\mathrm{float}})\geq-\delta_{\mathrm{q}},
\tag{7}
\]

and no identity, provenance, dimension, or incomplete-index gate fails. Confidence intervals are computed over independent query groups or datasets, not over individual documents treated as independent observations. The margins \(\delta_{\mathrm{ret}}\) and \(\delta_{\mathrm{q}}\) must be frozen before the report partition is opened.

## 4. Implementation and experimental record

### 4.1 Audited source boundary

The implementation audit evaluated five prototype subsystems whose scope-and-boundary summary is archived in the [2026-08-26 release results ledger](https://github.com/mattmre/USAXSI-Public-Research/blob/main/releases/2026-08-26_dense-retrieval-and-evidence-substrates/results/RESULTS.md) (prototype source scripts are omitted from the public archive):

- **Teacher-distillation subsystem:** lazy sentence-transformer loading, chunked normalized encoding, target interpolation, optional dimension projection, teacher ensembles, and alignment diagnostics;
- **Homeostatic-target subsystem:** the homeostatic target in Equation (1), zero-norm guards, and index-update batching;
- **Hybrid distillation trainer:** baseline, offline, and hybrid mode integration; checkpointed training; adapter/projection optimization; fallbacks; and vector synchronization;
- **Three-mode distillation benchmark harness:** a three-mode MTEB-oriented comparison harness;
- **Deterministic unit-contract suites:** mocked and synthetic behavior checks across teacher distillation, benchmark utilities, and homeostatic target generation.

The audit also found documentation drift. The February research note describes dimension mismatch as a hard failure and outside the scope of this study, whereas the current tracked helper enables a learned projection by default. Likewise, the prose protocol includes illustrative “expected output” numbers and qualitative expected patterns. These are examples, not observations, and are excluded from this manuscript's results.

### 4.2 Implemented modes

The engine exposes three modes. **Baseline** computes Equation (1) for candidates selected from the collision log. **Offline** creates pure teacher targets and applies an up-front corpus distillation pass. **Hybrid** computes the homeostatic target and then passes it through the teacher-target interpolation of Equation (3). The teacher helper returns the supplied student/homeostatic vectors when teacher encoding fails or dimensions cannot be reconciled; the engine also catches teacher failures and retains a homeostatic fallback. Training occurs within a checkpoint context, and the updated adapter output is synchronized into the vector store.

These are substantive implementation features, but several research-critical properties remain absent or unproven:

1. The main default training call does not include Equation (4)'s explicit anchor-retention term.
2. A successful update is not mandatorily conditioned on held-out non-inferiority before index mutation.
3. Teacher weight can be scheduled from training loss, but training loss is not a validated proxy for retrieval utility or retention.
4. The benchmark harness compares modes, but an execution artifact must bind code commit, environment, dataset snapshot, qrels, seeds, selected configuration, and all failures before it can support a paper result.
5. Pointwise target matching does not prove preservation of ranking neighborhoods or old/new representation compatibility.

### 4.3 Verification performed for this manuscript

On 26 August 2026, the following focused tests were run locally against the reference implementation:

| Scope | Command family | Outcome | What it establishes |
|---|---:|---:|---|
| Teacher targets and benchmark utilities | the teacher-distillation unit suite, the benchmark-utility unit suite | 97 passed | Tested software branches behave as asserted under their fixtures and mocks |
| Homeostatic target and vector synchronization | the homeostatic-target unit suite | 18 passed | Numerical guards and tested update utilities behave as asserted |

The working tree contained unrelated modifications and untracked research files; the tests therefore constitute a local bounded check, not immutable release evidence. No external model download, MTEB campaign, or end-to-end retrieval comparison was run for this manuscript.

## 5. Results

### 5.1 Confirmatory efficacy result

**No confirmatory efficacy result is available.** The proposed matched retrieval study has not been run under a frozen protocol with durable artifacts. Accordingly, this paper reports no improvement in nDCG, recall, retention, robustness, latency, or cost efficiency.

### 5.2 Software result

The bounded result is that the repository implements the target-construction and training seams needed to instantiate the three main arms, and 115 focused local tests passed during manuscript preparation. This evidence supports statements about code behavior only. It does not establish that the teacher is better than the student, that collision repulsion is semantically correct, that the projection generalizes, or that any trained adapter should be promoted.

### 5.3 Interpretation of the null historical trace

Identical mode scores in the inspected ignored artifact are compatible with several explanations: the selected candidates may not affect evaluated rankings; sedimentation cycles may be effectively no-ops; the teacher and student may be identical; evaluation may be too small or insensitive; or an implementation path may fail to introduce differentiated targets. Because the artifact lacks the provenance required to distinguish these possibilities, its proper status is **diagnostic lead**, not null hypothesis test. A valid experiment must directly verify target separation, adapter parameter change, changed rankings, and qrel-bound evaluation before interpreting equal end metrics.

## 6. Falsifiable study design

### 6.1 Research questions and hypotheses

The confirmatory study asks:

- **RQ1 (correction):** Does hybrid targeting improve held-out retrieval on queries drawn from the failure domain relative to unchanged and homeostatic-only baselines?
- **RQ2 (retention):** Does an explicit retention term prevent degradation on a frozen old-behavior query set?
- **RQ3 (interaction):** Is any benefit attributable to an interaction between teacher guidance and homeostatic correction rather than to teacher-only distillation?
- **RQ4 (compatibility):** Does the candidate remain valid after quantization and under the exact query/document encoder and index configuration intended for deployment?
- **RQ5 (cost):** Is any benefit large enough to justify teacher encoding, adapter training, index writes, and operational complexity?

The primary directional hypothesis is that at least one predeclared intermediate \(\alpha\) produces positive held-out correction lift over both unchanged and homeostatic-only controls while satisfying the retention and quantization gates. The corresponding null is that no eligible hybrid weight satisfies all gates. Teacher-only improvement without hybrid improvement rejects the proposed complementary mechanism. Training-loss improvement without held-out retrieval lift also rejects the efficacy claim.

### 6.2 Experimental arms

Use a matched factorial with identical data order, candidate trigger, adapter architecture, optimizer budget, seeds, and evaluation:

| Arm | Homeostatic target | Teacher target | Explicit retention | Purpose |
|---|---:|---:|---:|---|
| A0 unchanged | no | no | n/a | Frozen system baseline |
| A1 adapter sham | identity | no | no | Controls for training and write path |
| A2 homeostatic | yes | no | no | Existing correction baseline |
| A3 teacher-only | no | yes, \(\alpha=1\) | no | Conventional teacher-target control |
| A4 hybrid | yes | yes | no | Tests target interaction without retention |
| A5 retained homeostatic | yes | no | yes | Isolates retention contribution |
| A6 retained teacher | no | yes | yes | Teacher plus stability control |
| A7 retained hybrid | yes | yes | yes | Full proposed method |
| A8 oracle correction | qrel-informed direction | no | yes | Non-deployable headroom bound |
| A9 random-direction | norm-matched random | no | yes | Geometry/placebo control |

Predeclare \(\alpha\in\{0.25,0.50,0.75\}\) for selection. The endpoint cases are already represented by A2 and A3. A projection/no-projection subfactor is permitted only for teacher/student dimension mismatch. The projection is trained within each training fold, never globally.

### 6.3 Datasets and partitioning

Use at least three retrieval families with different domain characteristics; SciFact may be one family, but no claim may rest on SciFact alone. Candidate datasets should come from BEIR or MTEB with stable public versions and complete qrels [2,3]. Freeze dataset revisions and hashes.

Partition along two axes:

1. **Query groups:** training, selection, and report queries are disjoint. Near-duplicate questions and shared provenance groups must remain in one partition.
2. **Failure families:** collision or perturbation generators are divided so the report partition contains at least one family unseen during selection—for example, lexical distractors, domain-shift distractors, encoder-swap drift, and quantization perturbation.

The report partition remains sealed until all candidate weights, loss types, stopping rules, retention margins, and failure exclusions are frozen. If multiple datasets are used for selection, the final report must include at least one held-out dataset family rather than merely held-out queries from the same corpus.

### 6.4 Correction-event construction

For each training query, record the retrieved ranking, qrels, collision candidates, trigger reason, and vector lineage. A collision entry is admissible only if the supposedly irrelevant neighbor is demonstrably non-relevant under the frozen qrels or a blinded annotation protocol. Unjudged documents must not automatically be labeled noise. Maintain three trigger variants:

- repository heuristic: repeated collision frequency;
- qrel-filtered heuristic: frequency restricted to judged non-relevant items;
- norm-matched random trigger: equal candidate count without failure information.

This design tests whether the homeostatic signal carries meaningful failure information beyond simply moving vectors.

### 6.5 Training and selection

Train only the adapter and, where required, teacher projection. Keep the base encoder frozen. Use identical optimizer steps and effective examples across A1–A7. Report target cosine separation among \(h_i\), \(t_i\), and \(x_i\); if these targets are nearly identical, the study lacks a meaningful mechanism contrast and should stop before expensive training.

Select \(\alpha\), \(\lambda_{\mathrm{ret}}\), and learning rate on the selection partition with a lexicographic rule:

1. discard candidates that fail retention, identity, completeness, or quantization gates;
2. among eligible candidates, maximize macro-averaged correction nDCG@10;
3. break ties by lower total cost, then smaller adapter displacement.

The rule prevents a high new-domain score from compensating for unacceptable forgetting. The same frozen candidate is then evaluated once on the report partition.

### 6.6 Outcomes and inference

**Primary correction endpoint:** macro-averaged per-dataset change in nDCG@10 from A0 on report queries.  
**Primary retention endpoint:** change in nDCG@10 on the frozen retention set.  
**Secondary endpoints:** Recall@10, MRR@10, rank-flip rate, judged false-neighbor rate, cosine drift, neighborhood overlap, calibration of the collision trigger, quantized retention, wall time, peak memory, teacher encode time, and bytes written.

Use paired bootstrap confidence intervals over independent query groups within datasets, followed by a dataset-level random-effects or hierarchical summary when the number of families permits. Report each dataset separately regardless of the aggregate. Correct the predeclared A7 comparisons against A0, A2, and A3 for multiplicity, or identify one primary contrast and label the others secondary. Effect sizes and confidence intervals are mandatory; a thresholded p-value alone is insufficient.

The proposal is supported only if retained hybrid A7:

1. has a positive 95% lower confidence bound versus A0 on the primary correction endpoint;
2. exceeds A2 under the predeclared primary comparison;
3. is non-inferior on retention by Equation (6);
4. survives quantization by Equation (7);
5. produces zero wrong-space or incomplete-index executions; and
6. does not rely on one dataset whose exclusion reverses the aggregate conclusion.

### 6.8 Stop and failure rules

Stop and report the mechanism as unsupported if any of the following occurs after one repair attempt:

- target separation is negligible across the predeclared grid;
- adapter training reduces target loss but never changes held-out rankings;
- hybrid fails to beat homeostatic-only while teacher-only succeeds;
- correction lift is accompanied by retention failure;
- the selected weight changes across seeds or datasets without a predictable moderator;
- quantization removes the apparent gain;
- benefits disappear under qrel-filtered collisions;
- confidence intervals exclude the minimum practically important effect in the unfavorable direction; or
- complete artifact lineage cannot be reconstructed.

Negative and null outcomes remain part of the public record.

## 7. Limitations

First, centroid repulsion is a crude geometric intervention. Dense embedding spaces are anisotropic, and the arithmetic mean of collision vectors can point through a region containing relevant documents. A qrel-filtered control and local covariance-aware alternative are needed before interpreting the direction as corrective.

Second, a teacher is not an oracle. It can encode domain bias, inherit benchmark contamination, or simply disagree with the resident index's retrieval contract. Teacher alignment is therefore diagnostic; held-out relevance is authoritative for the experiment.

Third, target interpolation is pointwise. Retrieval depends on relative order across many documents, so MSE or cosine target matching can improve while ranking degrades. Rank-aware losses and direct ranking endpoints are required.

Fourth, the current implementation boundary is incomplete for the proposed claim. Its default engine path does not enforce the explicit retention objective or promotion veto defined here. Optional loss code elsewhere in the repository cannot be treated as integrated without call-contract tests and an end-to-end run.

Fifth, dimension projection introduces additional capacity and a leakage surface. A projection can absorb teacher-student differences on training items without learning a transferable cross-space relation. Same-dimension and projection controls must be reported separately.

Sixth, repeated online updates create dependence among observations. Query-level resampling that ignores cycles, users, or datasets will overstate precision. The study must use independent grouping and report temporal order.

Seventh, the proposed evaluation cannot establish general safety or production readiness. It addresses bounded retrieval utility, retention, compatibility, and cost under named datasets and perturbations.

## 8. Ethics and broader impact

Teacher-guided correction can transmit teacher biases into a smaller or locally adapted system. Collision logs may also encode sensitive queries, user behavior, or document contents. A production implementation should minimize retained text, separate evaluation authority from the trainable component, apply access controls, and publish aggregate diagnostics rather than raw sensitive events.

Adaptive retrieval can make ranking changes less visible than ordinary model releases. The use of an adapter does not eliminate accountability: a changed neighborhood may suppress or amplify documents, alter exposure, and affect downstream answers. Versioned encoder and index identities, reversible deployment, and an external promotion gate are therefore ethical as well as technical requirements.

Finally, the term “self-correction” can encourage anthropomorphic or inflated claims. This system does not know that it was wrong. It receives a heuristic collision signal, constructs a target, optimizes an adapter, and is evaluated under a bounded protocol. Public descriptions should preserve that distinction.

## Availability

This manuscript (`manuscript.md`), its typeset PDF (`paper.pdf`), BibTeX citation record (`citation.bib`), and the cohort scope-and-boundary summary ledger (`results/RESULTS.md` and JSON index) are openly archived under the Apache-2.0 License in the USAXSI Public Research repository (https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-08-26_dense-retrieval-and-evidence-substrates) and on the canonical USA Nexus Super Intelligence research portal (https://usaxsi.com/research/papers/hybrid-teacher-distillation/). Internal exploratory runner scripts and historical intermediate working snapshots not required to inspect the reported specifications and summary metrics are omitted from this public archive.

## 10. Status statement

This is a methods and preregistration paper. The target-construction mechanism, adapter training seams, fallbacks, and test harness exist. Focused unit tests pass locally. The mandatory retention objective and promotion policy described in the full proposal are not yet proven as an integrated path, and the confirmatory multi-dataset retrieval study is not evaluated in this study. **Utility, superiority, robustness, optimal teacher weight, novelty of the combined system, and production readiness remain unconfirmed.**

## 11. Conclusion

Hybrid teacher distillation with homeostatic correction is best understood as a controlled compromise among three signals: local geometric evidence of failure, an external semantic teacher, and a frozen record of behavior that must be retained. The first proposes where to move, the second proposes what semantic structure to follow, and the third decides whether the movement is acceptable. Combining the first two without the third risks replacing one uncontrolled drift with another.

The repository already implements a credible experimental substrate, but implementation is not evidence of efficacy. The next scientific step is consequently not a larger claim; it is a cleaner test. A matched factorial must demonstrate that intermediate teacher weighting contributes beyond homeostatic-only and teacher-only controls, that improvement survives held-out evaluation and quantization, and that old retrieval remains non-inferior. If it fails any of those conditions, the theory should be narrowed or rejected. If it passes, the resulting evidence will support a precise claim: not that a retrieval system “self-heals,” but that a bounded hybrid target can improve specified failures without sacrificing specified retained behavior under a reproducible representation contract.

---

## References

1. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *Proceedings of EMNLP-IJCNLP 2019*, 3982–3992. [https://doi.org/10.18653/v1/D19-1410](https://doi.org/10.18653/v1/D19-1410)
2. Muennighoff, N., Tazi, N., Magne, L., & Reimers, N. (2023). MTEB: Massive Text Embedding Benchmark. *Proceedings of EACL 2023*, 2014–2037. [https://doi.org/10.18653/v1/2023.eacl-main.148](https://doi.org/10.18653/v1/2023.eacl-main.148)
3. Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models. *NeurIPS 2021 Datasets and Benchmarks Track*. [https://arxiv.org/abs/2104.08663](https://arxiv.org/abs/2104.08663)
4. Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the Knowledge in a Neural Network. *NIPS Deep Learning and Representation Learning Workshop*. [https://arxiv.org/abs/1503.02531](https://arxiv.org/abs/1503.02531)
5. Furlanello, T., Lipton, Z. C., Tschannen, M., Itti, L., & Anandkumar, A. (2018). Born Again Neural Networks. *Proceedings of ICML 2018*, 1607–1616. [https://proceedings.mlr.press/v80/furlanello18a.html](https://proceedings.mlr.press/v80/furlanello18a.html)
6. Lin, S.-C., Yang, J.-H., & Lin, J. (2021). In-Batch Negatives for Knowledge Distillation with Tightly-Coupled Teachers for Dense Retrieval. *Proceedings of RepL4NLP 2021*, 163–173. [https://doi.org/10.18653/v1/2021.repl4nlp-1.17](https://doi.org/10.18653/v1/2021.repl4nlp-1.17)
7. Mao, Z., & Nakagawa, T. (2023). LEALLA: Learning Lightweight Language-agnostic Sentence Embeddings with Knowledge Distillation. *Proceedings of EACL 2023*, 1886–1894. [https://doi.org/10.18653/v1/2023.eacl-main.138](https://doi.org/10.18653/v1/2023.eacl-main.138)
8. Li, Z., & Hoiem, D. (2016). Learning without Forgetting. *Proceedings of ECCV 2016*, 614–629. [https://arxiv.org/abs/1606.09282](https://arxiv.org/abs/1606.09282)
9. Kirkpatrick, J., Pascanu, R., Rabinowitz, N., et al. (2017). Overcoming Catastrophic Forgetting in Neural Networks. *Proceedings of the National Academy of Sciences*, 114(13), 3521–3526. [https://doi.org/10.1073/pnas.1611835114](https://doi.org/10.1073/pnas.1611835114)
10. Zenke, F., Poole, B., & Ganguli, S. (2017). Continual Learning Through Synaptic Intelligence. *Proceedings of ICML 2017*, 3987–3995. [https://proceedings.mlr.press/v70/zenke17a.html](https://proceedings.mlr.press/v70/zenke17a.html)
11. Shenfeld, I., Damani, M., Hübotter, J., & Agrawal, P. (2026). Self-Distillation Enables Continual Learning. *arXiv:2601.19897v2*. [https://doi.org/10.48550/arXiv.2601.19897](https://doi.org/10.48550/arXiv.2601.19897)
12. Romero, A., Ballas, N., Kahou, S. E., Chassang, A., Gatta, C., & Bengio, Y. (2015). FitNets: Hints for Thin Deep Nets. *Proceedings of ICLR 2015*. [https://arxiv.org/abs/1412.6550](https://arxiv.org/abs/1412.6550)
13. Aljundi, R., Babiloni, F., Elhoseiny, M., Rohrbach, M., & Tuytelaars, T. (2018). Memory Aware Synapses: Learning What (Not) to Forget. *Proceedings of ECCV 2018*, 139–154. [https://openaccess.thecvf.com/content_ECCV_2018/html/Rahaf_Aljundi_Memory_Aware_Synapses_ECCV_2018_paper.html](https://openaccess.thecvf.com/content_ECCV_2018/html/Rahaf_Aljundi_Memory_Aware_Synapses_ECCV_2018_paper.html)
14. Shen, Y., Xiong, Y., Xia, W., & Soatto, S. (2020). Towards Backward-Compatible Representation Learning. *Proceedings of CVPR 2020*, 6368–6377. [https://openaccess.thecvf.com/content_CVPR_2020/html/Shen_Towards_Backward-Compatible_Representation_Learning_CVPR_2020_paper.html](https://openaccess.thecvf.com/content_CVPR_2020/html/Shen_Towards_Backward-Compatible_Representation_Learning_CVPR_2020_paper.html)
15. Ramanujan, V., Vasu, P. K. A., Farhadi, A., Tuzel, O., & Pouransari, H. (2022). Forward Compatible Training for Large-Scale Embedding Retrieval Systems. *Proceedings of CVPR 2022*, 19386–19395. [https://openaccess.thecvf.com/content/CVPR2022/html/Ramanujan_Forward_Compatible_Training_for_Large-Scale_Embedding_Retrieval_Systems_CVPR_2022_paper.html](https://openaccess.thecvf.com/content/CVPR2022/html/Ramanujan_Forward_Compatible_Training_for_Large-Scale_Embedding_Retrieval_Systems_CVPR_2022_paper.html)
