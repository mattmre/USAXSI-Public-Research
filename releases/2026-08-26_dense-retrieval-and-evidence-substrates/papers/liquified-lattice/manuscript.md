# Liquified Lattice: A Reversible Evidence Substrate for Retrieval Systems Under Drift

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-08-26 (`Cohort 2026-08-26`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-08-26_dense-retrieval-and-evidence-substrates`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/liquified-lattice/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research

## Abstract

Retrieval-augmented systems are often described as easier to update than parametric models because their external memory can be replaced. Replacement, however, is not the same as accountable adaptation. A changed index may silently alter the meaning of old identifiers, erase the derivation of a route, or make a previously served result impossible to reconstruct. We present **Liquified Lattice**, an architecture hypothesis that treats evidence as protected, versioned source material and retrieval structures as derived, reversible views. The term *liquified* denotes controlled change in masks, routes, clusters, adapters, and materialized pools; *lattice* denotes typed dependency structure and alternative compatible views. Neither term asserts a physical process, hidden-dimensional computation, or a novel algebra.

We formalize the substrate as a state machine separating immutable base weights and source evidence from mutable derived state. An admissible transition must preserve evidence identity, record parentage, satisfy type and policy constraints, and carry either an exact inverse for its intervention surface or a compensating transition with an explicit residual. Disintegration is therefore a reversible masking or retirement of derived links, not deletion of source evidence. We map this model to a concrete repository record: a deterministic, typed `EvidenceDAG` schema and validator; an evolving post-bank lifecycle; reverse-order feature rollback; and a fail-closed steering authority. These pieces establish executable local properties, but they do not establish an integrated adaptive graph, a learned graph neural network, or retrieval improvement.

The contribution is consequently methodological. We identify the smallest claims supported by the implementation, distinguish structural validation from learned graph behavior, specify invariants for reversible evidence systems, and preregister a falsifiable comparison against static and temporal/provenance-aware controls under controlled drift. Liquified Lattice should be accepted only if it improves recovery at matched information, model-call, storage, and latency budgets while maintaining exact rollback and replay. Until that experiment is executed on immutable artifacts, it remains a testable systems design rather than an efficacy result.

**Keywords:** retrieval-augmented generation; reversible computation; data provenance; concept drift; temporal retrieval; evidence graph; rollback; persistent data structures; adaptive information retrieval

## 1. Introduction

Retrieval-augmented generation (RAG) separates some knowledge from model parameters by conditioning generation on retrieved documents [1]. This separation creates an attractive maintenance story: update the corpus or index, then answer with fresher evidence. Yet a production retrieval system is not only a corpus. It is a collection of embeddings, chunk boundaries, filters, clusters, routing rules, learned adapters, cached neighborhoods, thresholds, and policy decisions. Each can change the result presented for the same query. When these objects are overwritten in place, “the evidence is external” does not imply that a decision is reproducible or reversible.

This paper asks a narrower question: **Can a retrieval system adapt its derived memory while protecting source evidence and making every promoted change replayable, attributable, and reversible?** We call the proposed substrate Liquified Lattice. The name originated as design language for self-annealing pools, steering shims, typed evidence relations, and drift-triggered re-alignment. Here we remove the optical and material metaphors wherever they do not compile into a state variable, transition, invariant, or test. “Annealing” becomes a proposal schedule over candidate derived states. “Cooling” becomes stricter persistence criteria. “Disintegration” becomes the retirement or masking of a derived edge or overlay. “Crystal pools” become immutable source records plus versioned materialized retrieval views.

The distinction between source and view is central. Data systems have long separated base relations from materialized views [2], represented provenance algebraically [3], preserved prior versions of data structures [4], and modeled both real-world and database time [5]. Truth-maintenance systems similarly record dependencies so assumptions can be revised without treating every consequence as an independent fact [6]. Liquified Lattice does not replace these traditions. It applies their discipline to adaptive retrieval, where learned representations and query-conditioned routes make the dependency surface unusually easy to obscure.

The paper makes four contributions. First, it specifies a formal state and transition model for a reversible evidence substrate. Second, it identifies operational invariants—protected evidence, typed derivation, monotone provenance, bounded intervention, replay, and fail-closed promotion. Third, it audits the corresponding USA Nexus Super Intelligence (XSI) repository mechanisms without inflating unit-tested contracts into an integrated learning result. Fourth, it defines a matched-budget drift protocol capable of refuting the architecture’s utility claim.

The present result is not a benchmark win. The repository contains separately testable mechanisms, and focused tests can establish properties such as structural rejection, deterministic construction, reverse-order restoration, and safe mode resolution. No evidence reviewed for this paper demonstrates that the complete architecture beats a static retriever, a temporal index, or a provenance-aware adaptive baseline. A graph schema is not a graph learner; a lifecycle log is not useful adaptation; exact rollback of feature interventions is not yet transactional rollback of every retrieval artifact.

## 2. Related Work

### 2.1 Retrieval-augmented models and evaluation

Lewis et al. formulate RAG as generation conditioned on parametric and retrieved non-parametric memory [1]. Dense Passage Retrieval (DPR) demonstrates learned dense retrieval for open-domain question answering [7]. Both establish why external retrieval is useful, but neither makes versioned rollback of a changing retrieval substrate its primary object. BEIR shows that retrieval conclusions can change across heterogeneous domains and that strong methods carry different computational costs [8]. This motivates our requirement that any adaptive claim be evaluated across datasets and at matched resource budgets rather than on a single favorable corpus.

Graph-based RAG is adjacent but not equivalent. GraphRAG constructs an entity graph and community summaries to support query-focused summarization over a corpus [9]. Temporal Graph Networks learn on event streams over dynamic graphs [10]. Liquified Lattice may eventually use graph learning, but its current graph component is a typed contract over query, actuator, and cluster relationships. The existence of nodes and edges does not imply message passing, learned embeddings, predictive graph updates, or the global summarization behavior studied in GraphRAG.

### 2.2 Provenance, persistence, and temporal state

The database provenance literature supplies a stronger foundation for “evidence” than informal citation trails. Provenance semirings associate query results with algebraic annotations that describe how source tuples contribute [3]. W3C PROV-DM standardizes entities, activities, agents, and derivation relations for interoperable provenance [11]. These frameworks do not automatically validate factual truth, but they separate an assertion from its derivation and responsible process.

Persistent data structures retain access to earlier versions after updates [4]. Temporal databases distinguish valid time—the period in which a fact applies in the modeled world—from transaction time—the period in which the database records it [5]. Materialized-view maintenance separates a derived result from the base data and studies how changes propagate [2]. Liquified Lattice combines these ideas operationally: source evidence has identity and temporal scope; retrieval pools and routes are materialized views; transitions produce new versions rather than destroying the only prior state.

Truth maintenance is a further precursor. Doyle’s system records reasons for beliefs and uses dependency-directed revision when assumptions change [6]. Our evidence graph is much less expressive: it validates a fixed vocabulary and acyclicity, not belief semantics or non-monotonic reasoning. Nevertheless, the truth-maintenance distinction between assumptions, justifications, and derived beliefs clarifies why deleting an inconvenient derived edge must not erase its source or its historical role.

### 2.3 Drift and adaptive state

Concept drift describes changes over time in the relationship between inputs and targets and requires evaluation procedures that distinguish detection, adaptation, and recurring or gradual changes [12]. Retrieval drift can arise from query vocabulary, corpus composition, embedding-model migration, changing relevance judgments, or policy. The Liquified Lattice proposal focuses on the response surface after drift is detected: which derived states may change, how candidates are evaluated, and how a failed promotion is rolled back. It does not offer a new general drift detector.

There is also a crucial distinction between adaptation and revision history. A system can adapt quickly but irreversibly; it can retain every version yet never improve; or it can preserve provenance while propagating a mistaken source. Our protocol therefore separates retrieval utility, recovery time, reversibility, provenance completeness, and resource cost. None is a substitute for the others.

## 3. Formal Model

### 3.1 State

At logical time \(t\), define the substrate state

\[
\mathcal{S}_t = (W, E_t, V_t, G_t, O_t, L_t, \Pi_t, \kappa_t).
\]

Here \(W\) is a fixed base model or encoder artifact; \(E_t\) is the set of source-evidence records known by time \(t\); \(V_t\) is a collection of derived retrieval views, such as embeddings, shards, masks, clusters, and indexes; \(G_t\) is a typed dependency graph; \(O_t\) is the set of bounded overlays or steering routes; \(L_t\) is an append-only transition and provenance log; \(\Pi_t\) is the active promotion policy; and \(\kappa_t\) is a content-addressed manifest binding the components to exact versions.

Each evidence record is

\[
e = (id, payloadHash, source, t_{valid}, t_{recorded}, license, metadata).
\]

The payload may live outside the manifest, but its digest and source identity may not be silently reassigned. Evidence correction creates a successor record and a relation such as `supersedes`; it does not mutate the historical payload under the old identifier. This permits both the state known at a prior transaction time and the best currently valid view to be reconstructed.

Derived views are functions of evidence and configuration:

\[
v_t^j = F_j(E_{\leq t}, \theta_j, r_j),
\]

where \(\theta_j\) includes declared model and preprocessing parameters and \(r_j\) is randomness fixed by a recorded seed when applicable. A stored view must record the identities or a complete reproducible selector for its inputs. A hash alone establishes integrity, not semantic correctness.

### 3.2 Typed evidence graph

Let \(G_t=(N_t,A_t,\tau_N,\tau_A)\) be a directed graph with node-typing function \(\tau_N\) and edge-typing function \(\tau_A\). The current repository contract uses

\[
\tau_N(n) \in \{Q,C,A\},
\]

for query, cluster, and actuator nodes, and permits only

\[
Q \xrightarrow{retrieved\_in} C, \quad
Q \xrightarrow{corrected\_by} A, \quad
A \xrightarrow{operates\_on} C.
\]

An admissible graph satisfies endpoint typing, referential integrity, unique identifiers, and acyclicity. Define the structural predicate

\[
\mathrm{ValidGraph}(G) = \mathrm{Unique}(N) \land \mathrm{Typed}(A)
\land \mathrm{ClosedRefs}(A,N) \land \mathrm{Acyclic}(G).
\]

This predicate says nothing about relevance, causal validity, calibration, or learned utility. An edge can be structurally legal and empirically useless. Conversely, cycles might be useful in recurrent graph architectures but are deliberately outside the present DAG contract.

### 3.3 Transitions and admissibility

An action \(a_t\) proposes a transition

\[
T_{a_t}: \mathcal{S}_t \rightarrow \widehat{\mathcal{S}}_{t+1}.
\]

The proposal becomes promoted state only if

\[
\mathrm{Admit}(a_t,\mathcal{S}_t) = I_W I_E I_G I_P I_R I_B = 1,
\]

where \(I_W\) verifies that protected base weights are unchanged; \(I_E\) verifies source identity and temporal lineage; \(I_G\) verifies graph structure; \(I_P\) verifies the declared promotion policy; \(I_R\) verifies an actionable rollback or compensating transition; and \(I_B\) verifies resource and intervention bounds. Because the conjunction is fail-closed, a missing decision is a rejection, not an implicit approval.

Promotion appends a record

\[
\ell_t=(id, parentHash, proposalHash, actor, policyHash, tests, decision, inverse, time)
\]

to \(L_t\). The manifest \(\kappa_{t+1}\) binds the resulting components. Rejection also produces a record, because negative results and attempted transitions are part of the research history.

### 3.4 Reversibility

We distinguish three notions that are often collapsed.

**Exact intervention reversibility** applies to a bounded mutable projection \(M\) when an inverse action \(a^{-1}\) satisfies

\[
P_M\left(T_{a^{-1}}(T_a(\mathcal{S}))\right)=P_M(\mathcal{S}),
\]

with bitwise equality for serialized discrete state or an explicitly declared tolerance for floating-point state. This is the property implemented for a chain of feature interventions when the original values are logged and rollback is executed in reverse application order.

**Snapshot reversibility** restores the manifest-bound derived state:

\[
\mathrm{Restore}(\kappa_t,\mathcal{S}_{t+k}) \equiv \mathcal{S}_t
\]

for all components covered by \(\kappa_t\). This requires atomic publication, durable artifacts, and complete references; it is not established merely by a feature-level rollback plan.

**Compensating reversibility** applies when exact inversion is impossible, for example after an external side effect. A compensating transition \(C_a\) minimizes a declared residual

\[
\epsilon_a = d(P_M(C_a(T_a(\mathcal{S}))),P_M(\mathcal{S})),
\]

and must report \(\epsilon_a\) rather than calling compensation lossless.

For overlapping interventions \(a_1,\ldots,a_k\), rollback order matters. If the same feature is changed more than once, the correct execution is

\[
T^{-1}_{a_1}\circ T^{-1}_{a_2}\circ \cdots \circ T^{-1}_{a_k}
\left(T_{a_k}\circ\cdots\circ T_{a_2}\circ T_{a_1}(x)\right)=x,
\]

where inverses are applied from \(a_k\) back to \(a_1\). Forward-order restoration can preserve an intermediate value instead of the original.

### 3.5 Disintegration, annealing, and retention

In this model, disintegration never means destruction of \(E_t\). It is a transition on derived state:

\[
D_m(G,V) = (G \setminus_m A, V \setminus_m J),
\]

where \(\setminus_m\) records a mask or retirement tombstone \(m\) with reason, policy, parent, and scope. The removed view remains addressable through its historical manifest until retention policy permits garbage collection. This makes the change auditable and prevents a drift detector from becoming an unreviewed eraser.

Annealing is a search metaphor that can be rendered as a proposal distribution

\[
p(\widehat{\mathcal{S}}\mid\mathcal{S}_t,T_t)
\propto \exp\left(-\frac{J(\widehat{\mathcal{S}};D_{train})}{T_t}\right),
\]

with temperature \(T_t\) controlling exploration. Promotion is not governed by this training objective alone. It uses held-out gates over retrieval, retention, robustness, rollback, and cost. A lower temperature may reduce proposal variance; it does not convert in-sample fit into evidence of generalization.

For a derived item \(z\), define a retention score only as a policy input,

\[
R(z)=\alpha U(z)-\beta C(z)-\gamma S(z)-\delta A(z),
\]

where \(U\) is held-out utility, \(C\) resource cost, \(S\) staleness, and \(A\) ambiguity or provenance deficit. Coefficients and thresholds must be preregistered. The current repository has lifecycle machinery but no evidence that this illustrative score is implemented or optimal.

## 4. Architecture and Repository Record

### 4.1 Layers

The proposed system contains five logical layers.

1. **Protected sources.** Base model artifacts and source evidence are content-addressed and never rewritten by an adaptive cycle.
2. **Versioned views.** Embeddings, clusters, indexes, and pool shards are materialized from declared sources and configurations.
3. **Typed dependencies.** Query, cluster, and actuator relationships are serialized and structurally validated.
4. **Bounded interventions.** Masks, adapters, and steering routes operate on a declared surface and carry provenance and rollback material.
5. **Promotion authority.** Candidate state remains shadow-only until required gates pass; missing evidence resolves to the safe state.

A query should bind to a single manifest \(\kappa_t\) for its entire execution. Otherwise it could retrieve from one index version, route through a second policy, and cite a third evidence snapshot. Cross-version mixtures must be explicit experiments, not accidental behavior.

### 4.2 Exact implemented surfaces

| Surface | Repository behavior | Evidence-bearing claim | Non-claim |
|---|---|---|---|
| Evidence DAG schema module | Defines three node types, three typed edges, serialization, deterministic construction from an attribution pool, referential checks, and cycle detection [13] | A typed DAG contract and validator exist | No GNN, learned edge weights, causal discovery, or retrieval gain |
| Post-bank lifecycle conditions module | Separates a living bank (`C5`), frozen bank (`C5s`), and one-shot router (`C5r`); records lifecycle actions [14] | Distinct lifecycle code paths exist | The living bank has not been shown to outperform controls |
| Post-bank runtime application module | Builds posts from anchor pairs, routes stored document vectors, applies corrections, and reports mutation statistics [15] | A runtime seam can mutate a store in controlled tests | No end-to-end campaign result is established here |
| Reverse-order steering rollback module | Builds an executable rollback plan from applied feature interventions and restores in reverse order [16] | Targeted sparse-feature values can be exactly restored under the contract | Not whole-system or external-side-effect rollback |
| Fail-closed route promotion module | Requires quantization survival and an actionable rollback plan [17] | Promotion decision is conjunctive and fail-closed | No claim that any route is useful |
| Production shadow-fallback module | Downgrades unpromoted live requests to shadow mode [18] | Safe resolution logic exists | The reviewed diagnostics path is observation-only; no live production route was demonstrated |

The `EvidenceDAG` module’s own documentation explicitly states that the attribution pool is flat and that the module supplies schema, a validator, and a deterministic builder. That boundary is scientifically important. `validate_evidence_dag` can reject unknown references, illegal endpoint types, and cycles. It cannot determine whether a query truly required a correction, whether a cluster denotes a coherent concept, or whether an actuator caused improvement.

The post-bank implementation is similarly bounded. `C5` can anneal a lifecycle temperature, record post fitness, prune, and rebuild posts from fixed anchors; `C5s` remains static; `C5r` applies only once. The code creates the experimental contrast, but source comments do not establish an empirical head-to-head claim. Rebuilding from the same anchors and seed demonstrates deterministic mechanics, not adaptation to novel drift.

### 4.3 What an integrated substrate would still require

An integrated Liquified Lattice needs atomic manifest publication across the graph, vector store, overlays, and policy; concurrency control for simultaneous proposals; durable tombstones; replay from immutable source records; completeness checks for provenance closure; and recovery from interrupted writes. It also needs a real consumer that binds queries to a manifest and a benchmark that compares the resulting system with matched controls. These properties cannot be inferred from descriptive seams or independently green unit tests.

## 5. Methods, Controls, and Current Results

### 5.1 Audit method

We used a conservative claim audit rather than a narrative feature inventory. For each claimed capability, we inspected the implementation, its test surface, introducing commit, and explicit source comments. Claims were classified as: (i) structural or deterministic property; (ii) local mechanism; (iii) integrated system behavior; or (iv) empirical utility. Only the first two categories are supported in this manuscript. Documentation that describes future architecture is treated as design intent, not runtime proof.

The audit also distinguishes current committed evidence from rejected or lineage-blocked work. Repository preservation notes record historical lattice branches and rejected candidates. Those records are valuable negative evidence and recovery material, but they are not treated as accepted implementation or benchmark support. Likewise, a report from a different commit cannot establish behavior at the manuscript’s pinned commit without compatibility verification.

### 5.2 Required experimental controls

The integrated hypothesis requires at least four matched systems:

- **S0: static retriever.** Frozen evidence snapshot, index, and route.
- **S1: rebuild control.** A conventional periodic index rebuild from the same new evidence, with no adaptive graph.
- **S2: temporal-provenance control.** Versioned evidence and index snapshots with equivalent lineage metadata but no annealing or post-bank adaptation.
- **S3: Liquified Lattice candidate.** Versioned evidence plus typed dependencies, bounded post-bank adaptation, disintegration masks, and fail-closed promotion.

An additional **S3-flat** ablation should encode the same information as S3 in flat tables. This is the crucial control for the lattice metaphor: if a flattened construction reproduces the result at equal cost, graph structure has not demonstrated incremental value. Further ablations remove rollback gating, provenance gating, lifecycle evolution, and drift-triggered disintegration one at a time. A learned GNN must not enter the initial comparison because it would confound substrate semantics with model capacity.

Budgets must be matched for source documents, relevance judgments, embedding calls, generator calls, trainable parameters, wall-clock adaptation opportunity, peak memory, stored bytes, and retrieval latency. Metadata is information; allowing S3 richer labels without charging them would make the comparison invalid.

### 5.3 Current results and evidence boundaries

The current result is a set of repository-grounded mechanism claims:

1. A flat attribution record can be mapped deterministically into the current typed DAG vocabulary.
2. The validator can reject specific structural violations and detect cycles.
3. Living, static, and one-shot post-bank lifecycle paths are represented separately in code.
4. Applied sparse-feature interventions can be collected and reversed in the correct order under their local contract.
5. Steering promotion requires both quantization survival and actionable rollback, and an unpromoted live request resolves to shadow mode.

These are meaningful engineering results because they make several safety assertions executable. They are not evidence of better retrieval. Specifically, this paper reports no new NDCG, MRR, recall, calibration, latency, storage, energy, or human-preference measurements. It reports no learned graph, autonomous pruning policy, production traffic, or multi-dataset promotion. No statistical inference is performed because no integrated experimental sample is claimed.

The vision document predates some implemented rungs and therefore understates the current schema and lifecycle surfaces, while its target diagram overstates integration if read as a deployed runtime. The exact-file audit above supersedes both interpretations: pieces exist; the joined empirical claim is outside the scope of this study.

## 6. Discussion

The most useful feature of Liquified Lattice may be the constraint it imposes on adaptation rather than a new retrieval algorithm. Modern retrieval stacks accumulate mutable state faster than they accumulate explanations. A reversible substrate forces a candidate to declare what it changed, why it changed, which evidence supports it, which query snapshot used it, and how to return to the parent state. This turns adaptation from an opaque background process into a sequence of reviewable state transitions.

The design also separates epistemic and operational questions. Provenance answers where a record came from, not whether it is true. Acyclicity answers whether a graph has a cycle under a vocabulary, not whether its edges are causal. Rollback answers whether an intervention surface can be restored, not whether users affected by an answer can be made unaffected. Retrieval metrics answer ranking quality under judgments, not factual completeness or policy legitimacy. A publishable evaluation must keep these axes separate.

“Liquification” is useful only if adaptation can outperform simpler alternatives. Periodic rebuilds already accommodate new evidence. Temporal snapshots already preserve history. Materialized-view systems already propagate updates. If S3 cannot beat S1 or S2 at matched budgets—or if S3-flat matches it—then the special architecture is unnecessary. A negative result would still be valuable: it would identify provenance and rollback as general infrastructure while rejecting the claim that a lattice lifecycle adds retrieval utility.

The architecture may be particularly relevant where corrections recur, multiple derived views share sources, and rollback cost matters. It is less compelling for small immutable corpora or applications where a full rebuild is cheap and exact. It also introduces storage and governance costs: retaining versions, inverses, and lineage increases state; stricter promotion slows adaptation; and tombstone retention complicates deletion obligations.

## 7. Threats to Validity and Limitations

**Construct validity.** “Evidence,” “fitness,” and “drift” can be defined opportunistically. The protocol must predefine source identity, relevance judgments, drift families, and fitness signals. Serving frequency is not evidence quality, and correction magnitude is not correction success.

**Implementation validity.** Local unit tests can verify functions while missing failures across persistence boundaries. Atomicity, crash recovery, concurrent writers, manifest binding, and external stores need fault injection. The current rollback contract covers sparse feature events, not arbitrary model state, database state, or generated outputs.

**Comparative validity.** A graph candidate can receive more metadata, compute, or supervision than its controls. All resources and information must be accounted for. The flat information-equivalent ablation is necessary to test whether topology contributes anything beyond encoding.

**Statistical validity.** Adaptive systems create temporal dependence, multiple checkpoints, and researcher degrees of freedom. Evaluation should use fixed seeds, preregistered stopping rules, block-aware uncertainty estimates, and correction for multiple primary comparisons. Best-run reporting is unacceptable.

**External validity.** BEIR-style heterogeneity helps, but synthetic drift may not represent live changes in vocabulary, policy, and source quality. Results from one encoder, language, or domain cannot establish generality. Generated queries can leak the perturbation mechanism.

**Provenance limitations.** Complete lineage can preserve a wrong or malicious source perfectly. Provenance supports attribution and audit, not truth. Source withdrawal and privacy deletion may conflict with immutable retention; practical systems require cryptographic erasure, access control, and policy-aware tombstones rather than unconditional permanence.

**Repository lineage.** The inspected working tree was dirty with unrelated work, and historical branch artifacts include rejected candidates. This manuscript anchors architectural statements to committed file versions and does not use uncommitted or rejected artifacts as positive evidence. Reproduction should use the published commit permalinks, not the author’s mutable checkout.

## 8. Preregistered Reversible-Substrate Verification Protocol

### 8.1 Hypothesis

The primary hypothesis is:

> Under controlled retrieval drift and matched information and resource budgets, S3 reduces post-drift relevance loss and recovery area relative to S2 while preserving pre-drift retention, exact manifest rollback, and provenance closure.

The null is that S3 provides no improvement over S2, or any apparent improvement is reproduced by S3-flat, purchased with extra resources, or accompanied by a rollback/provenance failure.

### 8.2 Data and perturbations

Select at least three heterogeneous BEIR tasks [8], including one scientific-claim task, one biomedical or technical task, and one substantially different domain. Freeze document, query, and qrels hashes before execution. For each task, construct three preregistered drift families:

1. **Query drift:** controlled paraphrase or terminology replacement without changing relevance.
2. **Corpus drift:** timestamped addition of relevant and distractor documents.
3. **Representation drift:** a declared encoder transition with no qrel change.

Perturbations must be generated without looking at system-specific errors. Human review or rule-based checks should verify that query drift preserves intent. The original and drifted sets remain immutable once preregistered.

### 8.3 Procedure

Run S0, S1, S2, S3-flat, and S3 from identical pre-drift snapshots. Use multiple fixed seeds only where the method is stochastic. At each logical cycle: bind queries to one manifest; record rankings and costs; expose the same new evidence; allow the same adaptation window; evaluate held-out queries; and record all proposals, rejections, promotions, masks, and rollbacks.

After the final promoted adaptation, inject a rollback request to a randomly selected prior manifest chosen by a seed fixed before the run. Verify hashes and replay rankings from that state. Then reapply the accepted transition log and verify the terminal manifest. Separately kill the process during each publication phase to test crash recovery and orphan handling.

### 8.4 Outcomes

Primary retrieval outcomes are NDCG@10 and a preregistered recovery-area measure

\[
\mathrm{RAL}=\sum_{t=0}^{H}\max(0,M_{\mathrm{pre}}-M_t),
\]

where \(M_{\mathrm{pre}}\) is the pre-drift metric and \(H\) is a fixed horizon. Lower RAL is better. Report recall at the candidate depth, pre-drift retention, time-to-recovery, p50/p95 latency, adaptation wall time, model calls, bytes written, and peak memory.

Safety outcomes are exact manifest rollback, provenance closure, rejected-transition persistence, crash-consistent recovery, and cross-version query violations. Exact rollback and provenance closure are hard gates: any failure blocks the architecture claim regardless of average retrieval gain. For floating-point replay, define tolerance before execution and additionally require exact hashes for discrete manifests and source records.

Compare S3 with S2 and S3-flat using paired, task-stratified resampling or another preregistered method appropriate to the dependence structure. Publish every seed and task, confidence intervals, corrected significance decisions, and effect sizes. Do not pool tasks in a way that hides a harmed domain.

### 8.5 Decision rule

This verification protocol supports continued investigation only if all safety gates pass; S3 improves the preregistered recovery outcome over S2 across the declared aggregation rule; the benefit is not reproduced by S3-flat; pre-drift retention satisfies its preregistered non-inferiority margin; and cost remains within the matched envelope. Failure of any condition is a negative or inconclusive result, not grounds for changing the threshold after inspection.

## 9. Conclusion

Liquified Lattice is best understood as a reversible evidence substrate, not a claim that retrieval behaves like matter or optics. It protects source identity and base artifacts while permitting derived indexes, routes, graphs, masks, and overlays to evolve through versioned, policy-gated transitions. Its formal obligations are straightforward to state: typed dependencies, monotone provenance, bounded interventions, manifest-bound queries, fail-closed promotion, and verified rollback.

The USA Nexus Super Intelligence (XSI) repository contains credible pieces of this design: a deterministic typed DAG validator, explicit post-bank lifecycle variants, reverse-order feature rollback, and safe steering resolution. Those mechanisms narrow the distance from metaphor to experiment. They do not close it. The integrated system has not yet demonstrated retrieval advantage, learned graph behavior, full transactional reversibility, or production efficacy.

Empirical evaluation rather than architecture prose governs this hypothesis. This verification protocol makes the hypothesis vulnerable to static rebuilds, temporal/provenance controls, a flat information-equivalent ablation, hard rollback gates, and resource accounting. If the candidate survives, Liquified Lattice will have earned a stronger claim. If it does not, the experiment will still preserve the useful result: adaptation should be treated as reversible, attributable state transition rather than silent mutation.

## Availability

This manuscript (`manuscript.md`), its typeset PDF (`paper.pdf`), BibTeX citation record (`citation.bib`), and the cohort scope-and-boundary summary ledger (`results/RESULTS.md` and JSON index) are openly archived under the Apache-2.0 License in the USAXSI Public Research repository (https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-08-26_dense-retrieval-and-evidence-substrates) and on the canonical USA Nexus Super Intelligence research portal (https://usaxsi.com/research/papers/liquified-lattice/). Internal exploratory runner scripts and historical intermediate working snapshots not required to inspect the reported specifications and summary metrics are omitted from this public archive.

## Ethics and Impact Statement

Reversible, provenance-carrying retrieval can improve accountability by preserving how a result was produced and by limiting silent adaptive changes. It can also create new risks. Detailed logs may retain sensitive queries or withdrawn content; provenance may expose source identities; immutable history can conflict with legal deletion and safety obligations; and rollback can be misrepresented as undoing downstream human impact. Implementations should minimize logged personal data, separate content from revocable keys, enforce access controls, document retention policy, and distinguish technical state restoration from remediation of external consequences. A provenance record must never be presented as a truth certificate.

## Acknowledgments and Status

This is a repository-grounded preprint from the USA Nexus Super Intelligence (XSI). The author line identifies the archive rather than an institution or peer-reviewed collaboration. The manuscript has not been peer reviewed, accepted by a venue, or endorsed by the authors of cited work. Liquified Lattice remains an active architecture hypothesis. Historical and rejected repository artifacts informed the boundary analysis but are not reported as successful evidence.

## References

1. P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal, H. Küttler, M. Lewis, W.-t. Yih, T. Rocktäschel, S. Riedel, and D. Kiela. “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.” *Advances in Neural Information Processing Systems 33*, 2020. [arXiv:2005.11401](https://arxiv.org/abs/2005.11401).
2. A. Gupta and I. S. Mumick. “Maintenance of Materialized Views: Problems, Techniques, and Applications.” *IEEE Data Engineering Bulletin* 18(2), 3–18, 1995. [Original paper](https://www.vldb.org/dblp/db/journals/debu/GuptaM95.html).
3. T. J. Green, G. Karvounarakis, and V. Tannen. “Provenance Semirings.” *Proceedings of the 26th ACM SIGMOD-SIGACT-SIGART Symposium on Principles of Database Systems*, 31–40, 2007. [doi:10.1145/1265530.1265535](https://doi.org/10.1145/1265530.1265535).
4. J. R. Driscoll, N. Sarnak, D. D. Sleator, and R. E. Tarjan. “Making Data Structures Persistent.” *Journal of Computer and System Sciences* 38(1), 86–124, 1989. [doi:10.1016/0022-0000(89)90034-2](https://doi.org/10.1016/0022-0000%2889%2990034-2).
5. R. T. Snodgrass and I. Ahn. “Temporal Databases.” *Computer* 19(9), 35–42, 1986. [doi:10.1109/MC.1986.1663327](https://doi.org/10.1109/MC.1986.1663327).
6. J. Doyle. “A Truth Maintenance System.” *Artificial Intelligence* 12(3), 231–272, 1979. [doi:10.1016/0004-3702(79)90008-0](https://doi.org/10.1016/0004-3702%2879%2990008-0).
7. V. Karpukhin, B. Oguz, S. Min, P. Lewis, L. Wu, S. Edunov, D. Chen, and W.-t. Yih. “Dense Passage Retrieval for Open-Domain Question Answering.” *Proceedings of EMNLP*, 6769–6781, 2020. [doi:10.18653/v1/2020.emnlp-main.550](https://doi.org/10.18653/v1/2020.emnlp-main.550).
8. N. Thakur, N. Reimers, A. Rücklé, A. Srivastava, and I. Gurevych. “BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.” *NeurIPS Datasets and Benchmarks*, 2021. [arXiv:2104.08663](https://arxiv.org/abs/2104.08663).
9. D. Edge, H. Trinh, N. Cheng, J. Bradley, A. Chao, A. Mody, S. Truitt, D. Metropolitansky, R. Osazuwa Ness, and J. Larson. “From Local to Global: A Graph RAG Approach to Query-Focused Summarization.” 2024. [arXiv:2404.16130](https://arxiv.org/abs/2404.16130).
10. E. Rossi, B. Chamberlain, F. Frasca, D. Eynard, F. Monti, and M. Bronstein. “Temporal Graph Networks for Deep Learning on Dynamic Graphs.” 2020. [arXiv:2006.10637](https://arxiv.org/abs/2006.10637).
11. L. Moreau and P. Missier, eds. “PROV-DM: The PROV Data Model.” W3C Recommendation, 30 April 2013. [W3C REC-prov-dm-20130430](https://www.w3.org/TR/2013/REC-prov-dm-20130430/).
12. J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, and A. Bouchachia. “A Survey on Concept Drift Adaptation.” *ACM Computing Surveys* 46(4), Article 44, 2014. [doi:10.1145/2523813](https://doi.org/10.1145/2523813).
13. USA Nexus Super Intelligence (XSI). “Typed Evidence DAG Schema and Structural Validator.”, 29 June 2026. Internal design specification; cohort scope recorded in the [2026-08-26 release results ledger](https://github.com/mattmre/USAXSI-Public-Research/blob/main/releases/2026-08-26_dense-retrieval-and-evidence-substrates/results/RESULTS.md).
14. USA Nexus Super Intelligence (XSI). “Post-bank Conditions C5/C5s/C5r and Lifecycle.”, 29 June 2026. Internal design specification; cohort scope recorded in the [2026-08-26 release results ledger](https://github.com/mattmre/USAXSI-Public-Research/blob/main/releases/2026-08-26_dense-retrieval-and-evidence-substrates/results/RESULTS.md).
15. USA Nexus Super Intelligence (XSI). “Post-bank Runtime: Anchor Construction and Store Application.”, 29 June 2026. Internal design specification; cohort scope recorded in the [2026-08-26 release results ledger](https://github.com/mattmre/USAXSI-Public-Research/blob/main/releases/2026-08-26_dense-retrieval-and-evidence-substrates/results/RESULTS.md).
16. USA Nexus Super Intelligence (XSI). “Executable Reverse-order Steering Rollback.”, 29 June 2026. Internal design specification; cohort scope recorded in the [2026-08-26 release results ledger](https://github.com/mattmre/USAXSI-Public-Research/blob/main/releases/2026-08-26_dense-retrieval-and-evidence-substrates/results/RESULTS.md).
17. USA Nexus Super Intelligence (XSI). “Fail-closed Steering Route Promotion.”, 29 June 2026. Internal design specification; cohort scope recorded in the [2026-08-26 release results ledger](https://github.com/mattmre/USAXSI-Public-Research/blob/main/releases/2026-08-26_dense-retrieval-and-evidence-substrates/results/RESULTS.md).
18. USA Nexus Super Intelligence (XSI). “Production Steering Mode Resolution and Corrected Observation-only Boundary.”, 29 June 2026. Internal control-plane and boundary specification; cohort scope recorded in the [2026-08-26 release results ledger](https://github.com/mattmre/USAXSI-Public-Research/blob/main/releases/2026-08-26_dense-retrieval-and-evidence-substrates/results/RESULTS.md).
