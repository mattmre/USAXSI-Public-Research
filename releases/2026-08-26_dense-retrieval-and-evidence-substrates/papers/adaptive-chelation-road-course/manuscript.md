# Adaptive Chelation for Dense Retrieval: A Constructed Positive Control and a Road-Course Safety Boundary

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-08-26 (`Cohort 2026-08-26`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-08-26_dense-retrieval-and-evidence-substrates`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/adaptive-chelation-road-course/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research

**Manuscript type:** Negative-results / methods paper  

## Abstract

Dense retrieval systems compress documents and queries into vectors whose coordinates are rarely guaranteed to remain equally useful under distribution shift, corpus change, or local neighborhood effects. This paper studies **adaptive chelation**, a family of inference-time interventions that centers a local retrieval neighborhood, suppresses selected embedding dimensions, and reranks the candidates that remain. The operative hypothesis is narrow: if a small subset of coordinates creates a query-local collapse, removing those coordinates can recover the semantic ordering. The safety question is harder: can a system decide when such an intervention helps without damaging ordinary queries?

We report two deliberately separated evidence classes. First, a deterministic constructed fixture contains four semantic coordinates and one planted collapse coordinate. The unmasked retriever places every relevant document below the evaluation cutoff; masking the known collapse coordinate restores all four relevant documents to rank one. A pairwise harmful-alignment rule, without being told the coordinate index, selects the planted coordinate and produces the same recovery. These are positive controls for mechanism and wiring, not evidence of open-world utility. Second, the USA Nexus Super Intelligence (XSI) road course exercises centered chelation, percentile masks, conservative guards, reformulation controls, static masks, and learned query gates on small slices of SciFact, NFCorpus, and FiQA2018. Those historical diagnostics found no stable promotion candidate: aggressive interventions commonly moved rankings in the wrong direction, conservative guards generally preserved the baseline by declining to intervene, apparent task-local gains did not survive confirmation, and stricter learned gates became safe but inert. Moreover, the legacy road-course metric artifacts are quarantined by a later metric-lineage audit; their exact retrieval values cannot serve as accepted quantitative evidence until regeneration under a complete qrels and provenance contract.

The resulting contribution is a safety boundary rather than a performance claim. A valid adaptive chelation system must outperform matched baseline and no-op controls on untouched data, report risk as a function of intervention coverage, bind every metric to complete relevance judgments and exact code, and fail closed when evidence is insufficient. No adaptive profile is promoted here, and no broad retrieval, self-healing, or deployment claim is made.

**Keywords:** dense retrieval; embedding intervention; dimension masking; selective prediction; negative results; information retrieval evaluation; representation anisotropy; fail-closed routing

## 1. Introduction

Bi-encoder retrieval makes a powerful engineering bargain. A model maps a query \(q\) and each document \(x\) into vectors, and an inexpensive similarity function ranks the corpus. Sentence-BERT made this pattern practical for semantic search by learning sentence embeddings that can be compared directly, avoiding the cost of evaluating every query-document pair with a cross-encoder [1]. The bargain also creates an exposed interface: ranking quality depends not only on what the encoder represents, but on the geometry induced by centering, normalization, dimensional correlations, corpus sampling, and the particular neighborhood used at inference.

Adaptive chelation is an attempt to intervene at that interface. The chemical metaphor is intentionally limited. A chelating agent binds a selected component; here, a mask suppresses coordinates considered harmful to a local ranking. In the implementation studied in this paper, the candidate neighborhood may be centered around its mean, a variance-derived binary mask may retain or remove coordinates, and cosine similarity is recomputed. An outer gate decides whether to use the altered ranking or retain the ordinary fast path. Related representation work has shown that dominant directions can sometimes be removed profitably [2], and learned coarse-to-fine embeddings can expose useful subspaces at multiple dimensionalities [3]. Those results make coordinate-selective retrieval plausible. They do not imply that a post-hoc, query-local mask is beneficial, nor that variance identifies nuisance rather than signal.

This distinction motivates the road-course design. A mechanism can be correct in a constructed case and unsafe as a default. Indeed, any masking method should pass a positive control in which the harmful direction is known, but the positive control is weak evidence about the prevalence, identifiability, or cost of that failure mode in natural text. Conversely, a conservative gate can appear safe simply because it almost never acts. If the control profile and the adaptive profile produce the same rankings, their tie cannot be counted as retrieval lift. A credible evaluation therefore needs at least three axes: **effectiveness when intervention is warranted**, **harm when it is not**, and **coverage**, the fraction of queries on which the intervention is actually active.

The USA Nexus Super Intelligence (XSI) road course was built to expose those distinctions. It combines a constructed collapse fixture with small real-data probes drawn from BEIR tasks. BEIR was explicitly designed to test heterogeneous and out-of-distribution retrieval behavior rather than a single homogeneous benchmark [4]. SciFact, one road-course task, asks systems to retrieve scientific evidence for expert-written claims [5]. NFCorpus and FiQA2018 provide adjacent domain and query distributions. The road course evaluated hand-set centered-chelation thresholds, percentile masks, reciprocal-rank-fusion reformulation, static masks learned from a training slice, one-feature conditional gates, and compact classifier gates. Its substantive outcome was negative: the tested interventions did not establish a stable, held-out case for promotion.

A subsequent audit found a separate evaluation defect. Several legacy callers computed nDCG from the relevance labels observed inside the retrieved list instead of from the complete positive-qrel set. This can inflate nDCG when some relevant documents are missed. The repository therefore marks the historical road-course retrieval metrics `incomparable across legacy metric revisions`. The single-positive constructed fixture is structurally unaffected by that particular denominator error, although it still lacks the complete artifact binding required for accepted evidence. We preserve this distinction throughout: the constructed fixture is a verified local positive control; the real-data road course is a directionally useful but quantitatively quarantined diagnostic record.

This paper makes four contributions.

1. It states adaptive chelation as a selective intervention problem rather than a universal embedding correction.
2. It reports a deterministic positive control in which a known and a learned one-coordinate mask both recover a planted collapse.
3. It synthesizes the road-course negative result without laundering historical, lineage-blocked metrics into accepted evidence.
4. It specifies a falsifiable protocol for deciding whether any future query-conditioned chelation policy is effective, safe, and worth its computational cost.

The central conclusion is intentionally conservative: the mechanism is possible, the current real-data evidence does not justify promotion, establishing an explicit non-regression boundary for query-conditional feature masking.

## 2. Related Work

### 2.1 Dense retrieval and heterogeneous evaluation

Sentence-BERT demonstrated how siamese and triplet objectives can produce fixed-width sentence vectors suitable for cosine retrieval [1]. The resulting efficiency enables broad retrieval experiments, but fixed-width embeddings should not be treated as coordinate-wise semantic contracts. Rotation, anisotropy, encoder training, and downstream normalization can redistribute information across the space.

BEIR formalized the need to evaluate retrieval models across heterogeneous tasks and domains [4]. Its analysis showed that generalization behavior differs materially across lexical, sparse, dense, late-interaction, and reranking approaches. This is directly relevant to adaptive chelation: a route that appears useful on one task or corpus window cannot be assumed to transfer. Our road-course use of SciFact, NFCorpus, and FiQA2018 is a small diagnostic sample from that broader principle, not a substitute for a full BEIR campaign.

SciFact is especially useful as a structured retrieval challenge because it pairs scientific claims with abstracts that support or refute them and supplies rationale annotations [5]. At the same time, its original collection is not synonymous with unconstrained scientific search. SciFact-Open later showed that systems developed on smaller corpora can degrade when moved to a 500,000-abstract open-domain collection [6]. That result reinforces our refusal to generalize from small sampled corpora.

### 2.2 Representation post-processing and subspace selection

Mu and Viswanath proposed removing a common mean vector and several dominant principal directions from word representations [2]. Their result is an important adjacent precedent: post-processing can improve a representation by subtracting globally shared structure. Adaptive chelation differs in three ways. It is local rather than corpus-global; its coordinate mask is axis-aligned rather than a projection away from learned principal components; and an online gate may choose whether to intervene. These differences matter because an axis-aligned variance statistic has no general guarantee of separating nuisance from semantic content.

Matryoshka Representation Learning trains embeddings whose prefixes remain useful at multiple granularities [3]. MRL addresses flexible capacity through the training objective, whereas the present road course applies post-hoc masks to an existing encoder. The comparison suggests a productive future control: if adaptive dimensionality is desired, a representation trained to be truncatable may be a stronger baseline than arbitrary coordinate deletion.

The wider literature on whitening, isotropy, pruning, and representation compression likewise shows that lower-dimensional or reconditioned spaces can work. None establishes the specific selection rule studied here. A representation may contain redundant coordinates, yet the identity of expendable dimensions can depend on the query, candidate set, encoder, and relevance relation. The road-course hypothesis is therefore not “fewer dimensions are better.” It is “a well-calibrated selector may sometimes identify a harmful subspace, and must abstain otherwise.”

### 2.3 Selective prediction and abstention

Selective prediction provides the closest decision-theoretic framing. A selective system predicts only on a covered subset of inputs and abstains elsewhere. Geifman and El-Yaniv study risk-coverage trade-offs and methods that control selective risk [7]; SelectiveNet jointly learns prediction and rejection [8]. Adaptive chelation can be represented similarly, except that abstention means retaining the baseline ranking rather than returning no answer. The intervention policy has coverage \(c\), intervention risk \(r_c\), and a cost relative to the baseline. A policy that obtains low risk by setting \(c=0\) is safe but useless. A policy that raises mean quality while hiding a damaging tail may still be unacceptable.

This perspective clarifies why false-positive interventions are first-class errors. Applying chelation to a query that did not need it can erase material evidence. False negatives merely leave the baseline unchanged; false positives can actively degrade it. Safety therefore requires asymmetric penalties, held-out calibration, and an explicit budget for harm.

### 2.4 Rank fusion and query reformulation controls

The road course also tested query reformulation combined through reciprocal rank fusion (RRF). RRF is a robust, simple method for combining rank lists and has been reported to outperform several individual and learned rank-combination methods [9]. Here, RRF is not part of the core chelation mechanism; it is an adjacent actuator and a control. Changing rankings mechanically is not evidence of improvement. A reformulator that alters many top-k lists but reduces judged relevance demonstrates that the route is active while failing the utility test.

### 2.5 Negative results and metric integrity

Information-retrieval experiments are unusually sensitive to qrels, cutoff, pooling, ties, candidate sampling, and query inclusion. nDCG requires an ideal discounted cumulative gain computed from the complete relevance population available for the query, not merely from retrieved positives [10]. The metric-lineage defect discovered after the original road course is therefore material. The correct response is not to delete the negative result or preserve its decimals as authoritative; it is to quarantine the quantitative artifacts, retain the qualitative failure modes as hypothesis-generating evidence, repair the metric contract, and regenerate without retuning.

This paper treats negative results as design information. Aggressive profiles expose harm; no-op guards expose the difference between safety and efficacy; non-repeating local gains expose instability; and inert strict gates expose inadequate positive supervision. Each narrows the next hypothesis.

## 3. Formal and Problem Framing

### 3.1 Baseline retrieval

Let an encoder \(f\) map a query or document into \(\mathbb{R}^d\). For query \(q\), let \(C_q=\{x_1,\ldots,x_n\}\) be the candidate set presented to the reranker. The baseline score is cosine similarity,

\[
s_0(q,x_i)=\frac{f(q)^\top f(x_i)}{\lVert f(q)\rVert_2\lVert f(x_i)\rVert_2}.
\]

The baseline ranking \(\pi_0(q)\) sorts by descending \(s_0\), with a deterministic document identifier used to resolve score ties.

### 3.2 Centered, masked reranking

Let the local center be

\[
\mu_q=\frac{1}{n}\sum_{i=1}^{n} f(x_i),
\]

and let \(m_q\in\{0,1\}^d\) be a binary mask. The chelated score is

\[
s_m(q,x_i)=
\cos\!\left(m_q\odot(f(q)-\mu_q),\;m_q\odot(f(x_i)-\mu_q)\right),
\]

where \(\odot\) denotes elementwise multiplication. The implementation’s original variance rule estimates the coordinate variance of \(C_q\), retains coordinates below a chosen percentile, and masks the high-variance tail. An inverted option retains high-variance coordinates instead. The outer activation threshold is based on the mean coordinate variance of the local cluster. These are heuristics, not estimators with a proven causal relationship to relevance.

### 3.3 Selective intervention

Let \(g(q,C_q)\in\{0,1\}\) be a gate. The delivered ranking is

\[
\pi_g(q)=
\begin{cases}
\pi_m(q), & g(q,C_q)=1,\\
\pi_0(q), & g(q,C_q)=0.
\end{cases}
\]

Define the per-query utility difference \(\Delta(q)=U(\pi_g(q))-U(\pi_0(q))\), where \(U\) is computed from a prespecified retrieval metric and complete relevance judgments. Three quantities must be reported jointly:

\[
c=\Pr[g=1],\qquad
G=\mathbb{E}[\Delta],\qquad
H_\tau=\Pr[\Delta<-\tau],
\]

where \(c\) is intervention coverage, \(G\) is mean gain, and \(H_\tau\) is the probability of a material regression larger than tolerance \(\tau\). Tail summaries and task-conditional estimates are also required. A no-op guard can have \(G=0\) and \(H_\tau=0\) because \(c\approx0\); that is a sentinel, not an improvement.

### 3.4 Promotion criterion

We define promotion as a decision about a named policy, not a favorable observation. A candidate is promotable only if it:

1. is frozen before final evaluation;
2. improves a prespecified primary endpoint on untouched queries;
3. respects a prespecified harm ceiling and latency budget;
4. has nontrivial intervention coverage;
5. survives repeat seeds and at least one transfer task;
6. beats matched baseline, random/no-op mask, and cost-matched reranking controls; and
7. emits complete metric and provenance lineage.

No policy in the current evidence set satisfies these requirements.

## 4. Datasets and Methods

### 4.1 Constructed semantic-collapse fixture

The deterministic fixture contains four topics. Each vector has five coordinates: four one-hot semantic coordinates and one collapse coordinate. For topic \(t\), the relevant document has value one at semantic coordinate \(t\) and zero elsewhere. A collapse distractor has value four on the collapse coordinate and zero semantic content. The query contains both the topic coordinate and the collapse coordinate with strength four. One relevant document is declared per query.

Under cosine scoring, the shared collapse coordinate causes distractors to dominate. The known-mask condition sets the collapse coordinate to zero for queries and documents. A learned-mask smoke condition computes, over query-relevant-distractor triples, the nonnegative excess elementwise alignment of distractors over relevant documents. It sums that harmful alignment per coordinate and masks the highest-scoring coordinate under a one-coordinate budget.

This fixture is intentionally easy and fully constructed. The relevant relation and failure-generating coordinate are built into the data. It answers only whether the evaluation path and mask learner can express the hypothesized recovery.

### 4.2 Real-data road-course tasks

The road-course record includes small sampled slices from SciFact, NFCorpus, and FiQA2018 as distributed through BEIR. The embedding path uses `sentence-transformers/all-MiniLM-L6-v2`. Experiments include 20-query quick diagnostics, 100-query sampled runs, repeated 50-query windows, and larger *evaluation-count* phases that cycle available judged queries under different sampled-corpus seeds. Counts such as “5,000-query phase” refer to judged query evaluations, not 5,000 distinct queries. Corpus subsets and query windows are smaller than the full tasks.

Because the historical retrieval metrics were produced by legacy callers now covered by the metric-lineage quarantine, this manuscript does not present those decimals as accepted estimates. We use the artifacts only to describe observed diagnostic patterns and the sequence of rejected hypotheses. Any future quantitative comparison must regenerate the road course after caller migration.

### 4.3 Candidate families

The road course traversed the following intervention families:

- **Always-centered chelation:** local centering and percentile masking on every query.
- **Thresholded chelation:** activate only when mean local variance exceeds a threshold; the percentile controls mask density.
- **Conservative guard:** a high threshold intended to preserve the ordinary fast path.
- **Query reformulation:** generate query variants and combine their rankings using RRF.
- **Static learned mask:** identify coordinates harmful on a training slice and apply one global mask to holdout queries.
- **Conditional masks:** learn a one-feature threshold over lexical or baseline-score features, with optional internal validation.
- **Classifier gate:** fit a compact logistic selector over query and baseline-ranking features, then require support and validation criteria before touching external holdout queries.

These candidates were developed iteratively. Therefore, later probes are exploratory unless their candidate and gate were frozen before the relevant holdout. The record cannot be reinterpreted as a single clean confirmatory experiment.

### 4.4 Metrics

The fixture reports nDCG@3, mean reciprocal rank, and recall@3. With exactly one relevant document per query, all three are straightforward rank-sensitive summaries. For a ranked list \(d_1,\ldots,d_k\), binary DCG is

\[
\operatorname{DCG@k}=\sum_{i=1}^{k}\frac{\mathbf{1}[d_i\in R_q]}{\log_2(i+1)},
\]

and nDCG divides by the ideal DCG computed using \(\min(k,|R_q|)\) positive gains [10]. MRR averages the reciprocal rank of the first relevant document; recall@k is the fraction of positive qrels retrieved within the cutoff.

Future road-course results must report per-query changes, confidence intervals or paired randomization/bootstrap uncertainty, intervention coverage, active-positive and active-negative counts, worst observed delta, task-specific outcomes, latency, and calibration. A metric tie is classified differently depending on whether the actuator was inactive (no-op tied) or changed the ranking (active-neutral).

### 4.5 Evidence classes

Table 1 prevents evidence of one kind from being used as evidence of another.

| Evidence class | What was executed | Permitted inference | Prohibited inference |
|---|---|---|---|
| Constructed positive fixture | Deterministic four-topic, five-coordinate retrieval and a one-coordinate learned mask | The mechanism and learner can recover the planted case | Natural failures have the same form; broad retrieval lift |
| Real small-slice diagnostics | Multiple sampled tasks, thresholds, reformulation, static and conditional gates | Current candidate families lack a stable promotion case; useful failure hypotheses | Accepted metric magnitudes; general benchmark ranking; production safety |
| Metric-lineage audit | Formal counterexample and caller inventory | Legacy road-course metrics require regeneration | That every historical direction must reverse |
| Runtime default | Conservative threshold with centering and quantization disabled by default | The implementation prefers a guarded baseline path | The default improves retrieval |

## 5. Controls

### 5.1 Baseline and identity controls

Every adaptive profile is paired with the ordinary retrieval ranking. The conservative guard is additionally useful as an identity control: when its gate stays on the fast path, it should reproduce the baseline exactly. Such equality validates wiring and fail-closed behavior but contributes zero evidence of lift.

### 5.2 Known-mask and learned-mask positive controls

The known-mask condition supplies the correct planted coordinate. It tests whether masking and evaluation can recover the intended ordering. The learned-mask condition is stronger but still constructed: it must identify the coordinate from supervised pairwise relationships rather than a provided index. Agreement between the two demonstrates that the learning rule can find the fixture’s designed signal.

### 5.3 Over-intervention and random-mask controls

An aggressive mask should be challenged by masks of matched density and by a deliberately destructive condition. If both adaptive and random deletion move retrieval similarly, the apparent effect is not evidence that the selected coordinates were special. A complete evaluation should also include an all-zero or near-zero representation control to catch “stable because dead” behavior: invariance is not correctness when material distinctions disappear.

### 5.4 Mechanically active but semantically neutral controls

The road-course instrumentation records action, mask density, ranking overlap, and query-reformulation changes. These distinguish a disconnected actuator from an active intervention that fails. Positive scalar temperature scaling of a score list is monotonic and cannot change ordering by itself; it is therefore a useful negative control against attributing a ranking rescue to score scaling.

### 5.5 Holdout and fail-closed gate controls

Conditional gates split development examples from an internal validation slice before external holdout. If no gate passes minimum support, positive mean-delta, and negative-example criteria, the policy returns the baseline. This arrangement tests whether stricter safety rules reduce harm. It does not prove that the gate is useful: a rule that rejects every intervention is safe and inert.

### 5.6 Metric-lineage control

Every accepted artifact must bind the metric name and cutoff, gain rule, ideal-ranking population, query-inclusion rule, qrels digest, implementation digest, canonical tie-break, input/result binding, and runner revision. Duplicate document identifiers must be rejected, complete positive qrels must be available, and legacy artifacts must be superseded rather than overwritten. These requirements are part of the experiment, not merely recordkeeping.

## 6. Results

### 6.1 Constructed positive control

We re-executed the two deterministic scripts in the local repository on 26 August 2026. In the unmasked condition, all four relevant documents fall below rank three; nDCG@3, MRR, and recall@3 are each 0.0. Masking coordinate 4 places the relevant document at rank one for each query; all three metrics become 1.0. The pairwise harmful-alignment learner assigns zero score to coordinates 0–3, a positive score to coordinate 4, selects coordinate 4 under its one-coordinate budget, and reproduces the known-mask recovery.

The magnitude of this recovery is not an estimate of expected real-world benefit. It is the designed separation between failing and passing conditions in a toy fixture. Its scientific value is as a positive control and regression test.

### 6.2 Historical road-course diagnostics

The historical road-course record reports the following repeated directional patterns:

1. Always-centered and low-threshold chelation frequently activated and degraded the sampled retrieval rankings.
2. Higher threshold guards generally stayed on the baseline fast path, preserving rankings without improving them.
3. Percentile changes altered mask density, demonstrating mechanical control, but did not produce a stable active profile.
4. RRF reformulation changed rankings but did not yield a consistent held-out gain.
5. Task-local windows occasionally appeared positive, particularly in exploratory FiQA2018 slices, but forced confirmation did not preserve the signal.
6. Global static masks sometimes improved a training slice and harmed holdout, an overfitting pattern.
7. One-feature conditional gates could reduce damage or fail closed, but small positive holdout observations did not repeat across adjacent seeds.
8. Compact classifier gates trained with sparse positive examples leaked harm; a stricter minimum-positive floor rejected every intervention and became inert.

These patterns support rejection of the tested candidate families. They do not support precise effect sizes, because the underlying retrieval metrics remain lineage-blocked.

### 6.3 No promotion

Across the reviewed record, no candidate simultaneously demonstrated positive held-out utility, nontrivial coverage, bounded negative tail, seed repeatability, and transfer. The supervised gate trainer accepted zero rules under its stated safety constraints. The road-course status surfaces accordingly list no shippable gate candidate, no golden candidate profile, and no default-promotable profile.

The runtime’s default chelation threshold was raised from the earlier aggressive value to a conservative guardrail, while centered chelation and quantization remained disabled by default. This was a harm-reduction configuration decision, not promotion of the method.

### 6.4 Evidence summary

| Question | Result | Status |
|---|---|---|
| Can coordinate masking repair the planted collapse? | Yes, with the known coordinate | Constructed positive control |
| Can a simple pairwise rule discover that coordinate? | Yes, in the same fixture | Constructed learned positive control |
| Did the real small-slice road course establish stable lift? | No promotion case | Historical diagnostic; exact metrics quarantined |
| Did conservative guarding preserve baseline behavior? | Generally by declining to act | Safety/no-op evidence, not efficacy |
| Did task-local apparent gains survive confirmation? | No | Negative diagnostic |
| Did stricter learned gates solve selection? | They became fail-closed and eventually inert | Negative diagnostic |
| Is adaptive chelation ready as an always-on default? | No | Explicitly not promoted |

## 7. Interpreting the Negative Result

The road-course result is not that dimension masking can never help. The fixture is a constructive counterexample to that absolute claim. The result is that the tested selectors did not reliably identify beneficial interventions in the sampled natural-data conditions.

Several mechanisms could explain the gap.

First, local variance is not semantic causality. A high-variance coordinate may encode precisely the distinction needed to retrieve a relevant document. Centering can also change the relative orientation of query and candidates before masking, so the intervention is more than “remove noise.” The over-chelation risk is structural: deleting a direction can create invariance by destroying both nuisance and material signal.

Second, beneficial cases appear sparse. The classifier-gate sweeps found too few positive mask examples in compact training slices. When safety constraints were loose, sparse-positive rules overfit and harmed holdout. When a minimum-positive floor was imposed, the system abstained everywhere. This is the expected risk-coverage tension of selective prediction, not an implementation embarrassment to hide.

Third, repeated sampled windows are correlated. Cycling queries with different corpus samples generates useful stress tests, but does not create independent qrels. Apparent gains can therefore recur because of shared queries or candidate structure. A confirmatory protocol needs untouched query groups and corpus partitions defined before candidate selection.

Fourth, the candidate class may be wrong. Axis-aligned masks assume harmful information is localized in individual encoder coordinates. Neural representations may distribute the relevant nuisance direction across a rotated subspace. A low-rank learned projection, a representation trained for nested dimensionality, or a reranker operating on richer token interactions may be a more appropriate intervention. Those alternatives must still face matched capacity and compute controls.

Fifth, the evaluation pipeline itself matters. The metric-lineage audit showed that plausible scores can be generated by an incorrect ideal denominator. This does not transform every negative direction into a positive one, but it blocks quantitative acceptance and threshold selection. Scientific restraint requires regenerating the results before making any claim stronger than “these candidates failed to earn promotion under the reviewed diagnostics.”

The negative result therefore advances the design in three ways. It changes the primary problem from mask construction to intervention selection; it elevates false-positive intervention rate and coverage to primary endpoints; and it imposes a fail-closed metric/provenance contract on all subsequent work.

## 8. Limitations and Threats to Validity

### 8.1 Construct validity

The constructed fixture plants an axis-aligned collapse coordinate and gives each query exactly one relevant document. It is designed to be solved by coordinate masking. It does not model polysemy, graded relevance, multiple relevant documents, encoder drift, adversarial corpus structure, or a harmful direction rotated across dimensions. The learned mask receives relevance-supervised triples, so it is not an unsupervised discovery result.

### 8.2 Internal validity

The road-course developed candidate thresholds and gates iteratively. Adaptive search over many profiles raises selection bias, and repeated windows can leak task-specific knowledge into later choices. Some probes use small train, validation, and holdout partitions. The record includes mechanical implementation changes during the sequence, such as making percentile settings affect mask density and changing reformulation from early stopping to fusion. Results before and after such changes are not estimates from one invariant system.

### 8.3 Metric validity

The largest limitation is the legacy nDCG implementation and incomplete metric lineage. Exact road-course values and decisions derived from them are not accepted evidence. Although the constructed fixture’s one-positive structure avoids the identified ideal-denominator inflation, its current output still needs immutable code, input, environment, and result bindings before archival acceptance. MAP additionally requires duplicate-ranking defenses identified by the repair protocol.

### 8.4 External validity

The natural-data experiments use a small MiniLM encoder and sampled subsets of three BEIR tasks. They do not cover full corpora, modern large embedding models, multilingual retrieval, long documents, late-interaction systems, hybrid lexical-dense retrieval, or production traffic. No claim is made about other models or domains.

### 8.5 Statistical validity

The reviewed artifacts emphasize point estimates and counts rather than a single preregistered paired analysis with confidence intervals. Query and window dependence complicates naive uncertainty estimates. A complete multi-corpus evaluation must define the independent resampling unit, report paired uncertainty, and control family-wise or false-discovery risk when comparing multiple gates.

### 8.6 Systems validity

Latency measurements from small local runs do not establish production cost. The intervention may require a scout retrieval, candidate-vector access, centering, masking, reranking, and gate features. Any utility estimate must be net of added latency, memory traffic, and implementation complexity.

## 9. Falsifiability and Hardware Evaluation Specification

We specify a preregistered adaptive-chelation road-course verification protocol.

### 9.1 Frozen hypotheses

- **H1 (mechanism):** On a suite of constructed collapses including axis-aligned, rotated low-rank, and distributed nuisance directions, a learned intervention recovers relevance above a baseline and matched random projection.
- **H2 (selection):** On untouched natural queries, a query-conditioned policy achieves positive mean paired utility at nontrivial coverage while satisfying a fixed harm ceiling.
- **H3 (transfer):** A selector trained on development tasks retains the direction of benefit on at least one preregistered transfer task without changing thresholds.
- **H4 (cost):** Net utility remains positive after including latency and compute penalties.

Failure of H2 is sufficient to block promotion even if H1 passes.

### 9.2 Data partitioning

Select at least three heterogeneous retrieval tasks before training. Partition by query identifier into development, calibration, and final test groups; ensure no query is repeated across groups, even under different corpus samples. Keep one task entirely untouched for transfer. Freeze corpus snapshots, qrels, encoder weights, tokenizer, sampling seeds, and candidate-pool construction. The final test labels remain inaccessible until the policy, mask budget, thresholds, and stopping rule are locked.

### 9.3 Candidate and control set

Compare:

1. unmodified baseline retrieval;
2. baseline plus an equal-cost reranking pass;
3. random masks matched by density;
4. global centering without masking;
5. fixed static masks;
6. query-conditioned axis-aligned masks;
7. a rotated low-rank projection of matched parameter count;
8. a trained nested-dimensional representation when feasible; and
9. a baseline-only abstention sentinel.

All candidates use the same candidate pool and deterministic tie-break. Hyperparameter budgets are matched or explicitly reported.

### 9.4 Primary endpoints and gates

Preselect one primary retrieval metric appropriate to complete qrels, such as nDCG@10, and one harm endpoint. Report mean paired delta, a 95% paired bootstrap interval over independent queries, intervention coverage, proportion of deltas below \(-\tau\), worst task-level mean, and latency. A candidate passes only if:

- the lower confidence bound for overall paired gain exceeds zero;
- coverage exceeds a prespecified minimum;
- the false-positive intervention rate and material-regression rate remain below fixed ceilings;
- no preregistered task crosses a negative safety boundary;
- the transfer task does not reverse materially; and
- the candidate beats random-mask and equal-cost controls.

The exact numeric ceilings must be selected before seeing final-test labels and justified by application risk. We do not invent them here.

### 9.6 Stop rules

Stop and report a negative result if any of the following occurs:

- the selector cannot obtain minimum coverage without violating the harm ceiling;
- a candidate is safe only because it never activates;
- a task-local gain disappears on the untouched transfer task;
- a metric artifact lacks complete lineage;
- the same final test is consulted during policy revision; or
- added compute overwhelms the measured retrieval benefit.

If stopped, retain the per-query failure taxonomy and freeze the rejected candidate. A new hypothesis requires a new untouched test set.

## 10. Ethics and Impact

Adaptive retrieval interventions can silently remove evidence. In scientific, medical, legal, or public-policy search, a false-positive mask could suppress the document that materially changes a decision. The system must therefore expose when an intervention occurred, preserve the baseline ranking for audit, and make rollback possible. It should not describe a stable ranking as correct without relevance evidence.

The constructed fixture contains no personal data. The real tasks are established research benchmarks, but their domain content can include sensitive scientific or financial claims. This work does not evaluate downstream factual correctness and should not be used as a clinical, legal, financial, or scientific-verification system.

Publishing negative results reduces the incentive to present mechanically active adaptive systems as self-improving. The main impact claim is procedural: abstention, controls, metric lineage, and explicit non-promotion are necessary when an inference-time actuator can degrade access to evidence.

## Availability

This manuscript (`manuscript.md`), its typeset PDF (`paper.pdf`), BibTeX citation record (`citation.bib`), and the cohort scope-and-boundary summary ledger (`results/RESULTS.md` and JSON index) are openly archived under the Apache-2.0 License in the USAXSI Public Research repository (https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-08-26_dense-retrieval-and-evidence-substrates) and on the canonical USA Nexus Super Intelligence research portal (https://usaxsi.com/research/papers/adaptive-chelation-road-course/). Internal exploratory runner scripts and historical intermediate working snapshots not required to inspect the reported specifications and summary metrics are omitted from this public archive.

## 12. Status and Claim Boundary

**Publication status:** Archive manuscript; not peer reviewed. Prepared in a scholarly format suitable for external review, but not represented as accepted by arXiv, Google Scholar, a conference, or a journal.

**Confirmed locally:** the current deterministic constructed fixture fails unmasked, recovers when the planted coordinate is masked, and the pairwise learner selects that planted coordinate.

**Diagnostic but quantitatively quarantined:** the historical small-slice road course records repeated active-negative, no-op, non-repeating, overfitting, and inert-gate patterns. Exact retrieval values remain `incomparable across legacy metric revisions` due to metric-definition changes across historical runs.

**Not established:** broad retrieval efficacy; superiority over standard post-processing or trained adaptive representations; safe query-level routing; cross-model or cross-corpus transfer; production latency; self-healing behavior; or any basis for enabling active chelation by default.

## 13. Conclusion

Adaptive chelation has a coherent mechanism and a sharp safety problem. In a constructed five-coordinate world, deleting the planted collapse coordinate restores retrieval perfectly, and a simple supervised pairwise rule discovers the same coordinate. In sampled natural-data diagnostics, however, the tested variance masks, centered rerankers, reformulators, static masks, and learned gates did not earn promotion. Aggressive policies often harmed rankings; conservative policies were safe largely because they abstained; local positive observations failed confirmation; and strict gates ultimately became inert.

The right conclusion is neither triumph nor abandonment. Coordinate-selective retrieval remains a falsifiable hypothesis, but evidence must move from mechanism to selection. A credible next result requires untouched queries, heterogeneous transfer, matched active controls, explicit risk-coverage reporting, complete qrels, immutable metric lineage, and a fail-closed promotion rule. Until those conditions are met, adaptive chelation is a useful fixture and a research program—not a default retrieval actuator.

## References

[1] Nils Reimers and Iryna Gurevych. 2019. “Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.” *Proceedings of EMNLP-IJCNLP 2019*, 3982–3992. DOI: [10.18653/v1/D19-1410](https://doi.org/10.18653/v1/D19-1410). [ACL Anthology](https://aclanthology.org/D19-1410/).

[2] Jiaqi Mu and Pramod Viswanath. 2018. “All-but-the-Top: Simple and Effective Postprocessing for Word Representations.” *International Conference on Learning Representations (ICLR)*. [OpenReview](https://openreview.net/forum?id=HkuGJ3kCb).

[3] Aditya Kusupati, Gantavya Bhatt, Aniket Rege, Matthew Wallingford, Aditya Sinha, Vivek Ramanujan, William Howard-Snyder, Kaifeng Chen, Sham Kakade, Prateek Jain, and Ali Farhadi. 2022. “Matryoshka Representation Learning.” *Advances in Neural Information Processing Systems 35*. DOI: [10.52202/068431-2192](https://doi.org/10.52202/068431-2192). [Proceedings](https://papers.nips.cc/paper_files/paper/2022/hash/c32319f4868da7613d78af9993100e42-Abstract-Conference.html).

[4] Nandan Thakur, Nils Reimers, Andreas Rücklé, Abhishek Srivastava, and Iryna Gurevych. 2021. “BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.” *NeurIPS 2021 Datasets and Benchmarks Track*. arXiv: [2104.08663](https://arxiv.org/abs/2104.08663). [Proceedings PDF](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/65b9eea6e1cc6bb9f0cd2a47751a186f-Paper-round2.pdf).

[5] David Wadden, Shanchuan Lin, Kyle Lo, Lucy Lu Wang, Madeleine van Zuylen, Arman Cohan, and Hannaneh Hajishirzi. 2020. “Fact or Fiction: Verifying Scientific Claims.” *Proceedings of EMNLP 2020*, 7534–7550. DOI: [10.18653/v1/2020.emnlp-main.609](https://doi.org/10.18653/v1/2020.emnlp-main.609). [ACL Anthology](https://aclanthology.org/2020.emnlp-main.609/).

[6] David Wadden, Kyle Lo, Bailey Kuehl, Arman Cohan, Iz Beltagy, Lucy Lu Wang, and Hannaneh Hajishirzi. 2022. “SciFact-Open: Towards Open-Domain Scientific Claim Verification.” *Findings of EMNLP 2022*, 4719–4734. DOI: [10.18653/v1/2022.findings-emnlp.347](https://doi.org/10.18653/v1/2022.findings-emnlp.347). [ACL Anthology](https://aclanthology.org/2022.findings-emnlp.347/).

[7] Yonatan Geifman and Ran El-Yaniv. 2017. “Selective Classification for Deep Neural Networks.” arXiv: [1705.08500](https://arxiv.org/abs/1705.08500).

[8] Yonatan Geifman and Ran El-Yaniv. 2019. “SelectiveNet: A Deep Neural Network with an Integrated Reject Option.” *Proceedings of the 36th International Conference on Machine Learning*, PMLR 97:2151–2159. [PMLR](https://proceedings.mlr.press/v97/geifman19a.html). arXiv: [1901.09192](https://arxiv.org/abs/1901.09192).

[9] Gordon V. Cormack, Charles L. A. Clarke, and Stefan Büttcher. 2009. “Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.” *Proceedings of SIGIR 2009*, 758–759. DOI: [10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114).

[10] Kalervo Järvelin and Jaana Kekäläinen. 2002. “Cumulated Gain-Based Evaluation of IR Techniques.” *ACM Transactions on Information Systems* 20(4):422–446. DOI: [10.1145/582415.582418](https://doi.org/10.1145/582415.582418).
