# Representation Migration in Dense Retrieval: Oracle-Governed Compatibility Across Versioned Embedding Spaces

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-08-26 (`Cohort 2026-08-26`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-08-26_dense-retrieval-and-evidence-substrates`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/representation-migration/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research

**Document status:** Scholarly preprint; not peer reviewed  
**Evidence status:** Methods and software contracts are directly inspectable. The historical encoder-swap score tables are lineage-blocked and are not treated as accepted quantitative findings.

## Abstract

Dense retrieval systems turn queries and documents into vectors and rank documents by a distance or similarity function. This architecture creates an operational dependency that is easy to miss during model upgrades: a document index is not merely a collection of numbers, but a materialized view of a particular encoder, preprocessing pipeline, normalization rule, distance metric, and corpus snapshot. Replacing only the query encoder can therefore leave every component numerically well formed while making query and document coordinates semantically incompatible. We call the resulting systems problem **representation migration**.

This paper develops an evidence-governed formulation of representation migration and reports the design record of a small encoder-swap study in the USA Nexus Super Intelligence (XSI) archive. The study separated a frozen mixed-version condition, re-embedding with the original encoder, full re-embedding with the new encoder as an oracle, and supervised bounded and unbounded post-hoc bridges. The design used Sentence-BERT-family encoders, deterministic projections, anchor/evaluation separation, SciFact and NFCorpus slices, and repeated seeds. A subsequent audit discovered an invalid nDCG lineage in shared historical evaluation code. Consequently, the numerical tables from the swap study are quarantined: they may motivate hypotheses, but they cannot establish comparator ordering, effect size, or promotion. The admissible finding is methodological. Full re-embedding is the necessary control for distinguishing failure of the target representation from failure of a migration mechanism, and any bridge must be versioned, costed, validated on held-out structures, and bound to exact metric and corpus lineage.

We formalize these requirements as a representation application binary interface (ABI), distinguish query-to-old-space and corpus-to-new-space bridges, and define fail-closed routing conditions. We then specify a falsifiable regeneration protocol that compares native old-space retrieval, incompatible mixed-space retrieval, a target-space oracle, trained compatibility methods, and abstention under matched information and compute budgets. The contribution is not a claim that a particular adapter solves migration. It is a rigorous experimental and systems framework for determining when backfill can safely be avoided, when compatibility is only apparent, and when the only defensible action is to abstain or rebuild the index.

**Keywords:** dense retrieval; embedding compatibility; representation migration; backward-compatible learning; vector databases; model upgrades; metric lineage; reproducibility; abstention; information retrieval

## 1. Introduction

Dense retrieval is commonly described as a two-stage computation: encode a query, then search a precomputed collection of document vectors. Sentence-BERT made efficient semantic comparison practical by producing fixed-size sentence embeddings suitable for cosine-based search [1]. Dual-encoder retrieval systems such as Dense Passage Retrieval showed that separately encoded questions and passages could support large-scale retrieval [2]. Modern vector indexes then make nearest-neighbor search over those stored representations operationally attractive [3]. The resulting decomposition is powerful precisely because expensive document encoding can be amortized across many queries.

That same amortization turns the document index into a long-lived dependency. When an embedding model is updated, the query service may change immediately while millions or billions of resident document vectors remain products of the old model. The old and new models can have the same output dimension and both can emit finite, normalized vectors, yet their axes need not encode the same semantic relations. A cosine score between such vectors is computable without necessarily being meaningful. Shape equality is therefore a type check, not a compatibility proof.

The literature on backward-compatible representation learning has recognized the cost of recomputing gallery embeddings, often called backfilling. Backward-compatible training (BCT) trains a new visual representation to remain comparable with a prior gallery [4]. Learning Compatible Embeddings (LCE) extends this family with center alignment and transformations [5]. Forward-compatible training (FCT) stores side information under the old model to facilitate an unknown future upgrade [6]. Other work explores compatibility across multiple historical versions [7] and adversarial or boundary-aware constraints [8]. These methods establish that compatibility can be an explicit learning objective rather than an accidental property. They do not, however, make compatibility automatic, nor do results in image retrieval transfer without testing to text retrieval, heterogeneous relevance judgments, or an independently trained off-the-shelf encoder swap.

This paper adopts a narrower and more operational thesis:

> An encoder upgrade is a migration between versioned coordinate systems, and the migration mechanism must be evaluated as a first-class retrieval component against a complete target-space re-embedding oracle.

The oracle is central. Suppose an old index performs well with an old query encoder, while a new query encoder performs poorly against that old index. Two explanations remain entangled. The new encoder may simply be worse for the task, or it may define a useful representation that is incompatible with the resident index. Re-encoding the corpus with the new encoder separates those cases. If the fully migrated target system is also poor, an alignment method has no useful target to recover. If the target-space system is strong while a proposed bridge remains weak, the limitation belongs to the bridge, its supervision, or its budget—not to the premise of the new representation.

The USA Nexus Super Intelligence (XSI) archive constructed a query-encoder-swap arena around this separation. It compared native/frozen behavior, an original-encoder re-embedding no-op control, a new-encoder full re-embedding oracle, and supervised post-hoc adapters over held-out query slices. The historical run records cover SciFact and NFCorpus with multiple seeds. Later, a scientific audit found that a shared legacy nDCG implementation inferred its ideal denominator from retrieved positives rather than the complete positive-qrel set. The archive therefore marks the swap tables `incomparable across legacy metric revisions`. This paper honors that designation. It reports the design, current software contracts, and limitations; it deliberately does not promote the historical values as accepted results.

The contributions are fourfold:

1. We formulate dense-retrieval model replacement as representation migration, with explicit old, new, and mixed-version systems.
2. We define an oracle-governed comparison that distinguishes target-representation viability from bridge recovery.
3. We describe an executable representation ABI and fail-closed resolver that bind model identity, preprocessing, geometry, corpus state, bridge evidence, and deployment cost.
4. We specify a preregisterable regeneration protocol with negative controls, complete metric lineage, matched budgets, and decision rules that can falsify the claim that a bridge avoids backfill safely.

## 2. Related Work

### 2.1 Dense representations and retrieval evaluation

Bi-encoder systems depend on a shared geometry. Sentence-BERT trains siamese or triplet structures so that independently produced sentence vectors can be compared using a chosen similarity function [1]. Dense Passage Retrieval similarly learns question and passage encoders whose dot products support candidate retrieval [2]. Approximate nearest-neighbor methods such as hierarchical navigable small-world graphs improve search efficiency over stored vectors [3], but the index cannot repair a semantic mismatch introduced upstream. It will faithfully return neighbors under whatever geometry it is given.

Evaluation breadth matters because embedding quality is not scalar. BEIR was designed as a heterogeneous zero-shot retrieval benchmark and exposed substantial variation across domains and retrieval methods [9]. MTEB broadened evaluation across embedding tasks, datasets, and languages and likewise found no method that dominates all settings [10]. These findings motivate cross-dataset migration tests. A bridge that appears adequate on one collection may exploit dataset-specific relations, anchor frequency, or query structure.

Rank-based measures also require complete lineage. Discounted cumulative gain and normalized DCG were introduced to account for graded relevance and position [11]. The normalization denominator depends on an ideal ranking defined from the available relevance judgments, not merely the positives recovered by a particular system. Any implementation that derives the ideal denominator from its own retrieved hits can inflate scores and can change comparator behavior. Metric name alone is therefore insufficient provenance; the gain rule, ideal population, cutoff, query inclusion rule, qrels snapshot, tie policy, and implementation must accompany a reported value.

### 2.2 Backward- and forward-compatible representations

Shen et al. formalized backward compatibility for retrieval embeddings and proposed training a new model so its query representations remain usable with an old gallery [4]. This is directly adjacent to representation migration: both seek to avoid a full backfill. LCE provides direct and transformed alignment variants and evaluates compatibility under changes in architectures, losses, data, and feature dimensions [5]. AdvBCT further balances compatibility and discrimination through adversarial distribution alignment and boundary constraints [8]. These works demonstrate that same-version quality and cross-version quality are different objectives.

FCT changes the temporal contract. Instead of constraining the future model alone, it stores side information when the old model is trained, then uses that information to facilitate a future transformation [6]. This is valuable because it makes migration readiness part of the representation artifact. Hu et al. study multiple model versions and historical consumers, learning transformations that preserve compatibility across an embedding lineage [7]. Their setting emphasizes a point shared by our formulation: version history is part of the object being served, not an administrative detail.

Most of this literature evaluates learned visual or recommender representations in training regimes designed for compatibility. The USA Nexus Super Intelligence (XSI) swap record instead concerns a post-deployment text-retrieval scenario in which independently trained off-the-shelf sentence encoders are exchanged after an index exists. That distinction changes the likely difficulty. An unconstrained new encoder has no reason to preserve the old basis, neighborhood structure, or calibration. A post-hoc transform must infer the relationship from anchors and must generalize beyond them.

### 2.3 Alignment and transport between embedding spaces

Linear alignment has a substantial lineage in bilingual embedding research. Orthogonal Procrustes methods learn a rotation from paired anchors while preserving monolingual geometry; Artetxe et al. showed that strong cross-lingual mappings could be learned with limited bilingual supervision [12]. Generalized Procrustes analysis maps multiple spaces into a shared latent space and can improve approximate alignment [13]. These results make Procrustes-style transforms sensible baselines for representation migration.

They also expose an important threat. A global orthogonal map is appropriate only when the two spaces are approximately isometric over the relevant support. Independently trained neural encoders may differ through anisotropy, nonlinear warping, task emphasis, dimensionality, normalization, truncation, and local neighborhood structure. A low training loss on frequent anchors does not show that ranking relations are preserved for rare concepts or held-out domains. Linear, low-rank, piecewise, and nonlinear bridges should therefore be treated as competing hypotheses, each charged for supervision and deployment cost.

### 2.4 Concept drift versus representation migration

Concept drift usually denotes a change in the statistical relation between inputs and targets over time [14]. Representation migration can occur with no change in documents, queries, or relevance at all. Only the encoder version changes. Conversely, real deployments may experience both: the corpus and information needs evolve while the coordinate system is upgraded. Separating these factors is essential. A migration study should freeze the corpus and qrels when testing coordinate compatibility; a drift study may then vary the data distribution under a separately versioned protocol.

## 3. Problem Formulation

Let \(\mathcal{Q}\) be a query domain, \(\mathcal{D}\) a document corpus, and \(Y(q,d)\) a relevance relation. An encoder version \(v\) supplies a query map

\[
f_v^Q: \mathcal{Q}\rightarrow\mathbb{R}^{d_v}
\]

and a document map

\[
f_v^D: \mathcal{D}\rightarrow\mathbb{R}^{d_v}.
\]

A same-version retrieval system ranks documents with a declared score \(s_v\), for example cosine similarity,

\[
S_{v,v}(q,d)=s_v\!\left(f_v^Q(q),f_v^D(d)\right).
\]

After an upgrade from \(o\) to \(n\), the naïve mixed system computes

\[
S_{n,o}(q,d)=s\!\left(f_n^Q(q),f_o^D(d)\right).
\]

This expression is defined numerically when dimensions agree (or after an arbitrary projection), but semantic comparability is an empirical property. We define the **full-migration oracle** as

\[
S_{n,n}(q,d)=s_n\!\left(f_n^Q(q),f_n^D(d)\right),
\]

with the entire evaluated corpus encoded under version \(n\). “Oracle” here means an experimental control with privileged backfill access, not an assumption that the new model is optimal.

A reverse bridge \(T_{n\rightarrow o}^{Q}\) maps new queries into the resident old space:

\[
S_{TQ}(q,d)=s_o\!\left(T_{n\rightarrow o}^{Q}(f_n^Q(q)),f_o^D(d)\right).
\]

It permits zero corpus writes but adds per-query transformation cost. A forward bridge \(T_{o\rightarrow n}^{D}\) maps resident documents toward the target space:

\[
S_{TD}(q,d)=s_n\!\left(f_n^Q(q),T_{o\rightarrow n}^{D}(f_o^D(d))\right).
\]

It requires materializing a transformed index, though it may cost less than rerunning the full document encoder. A compatibility-trained new model is another reverse-path method: the transformation is absorbed into \(f_n^Q\) during training.

For retrieval metric \(M\), define an oracle-relative recovery statistic only after metric correctness is established:

\[
R(T)=\frac{M(T)-M(n,o)}{M(n,n)-M(n,o)}.
\]

This statistic is undefined when the denominator is zero and can be misleading when the oracle is worse than the old native system. We therefore require the unnormalized metrics, uncertainty, and same-version old and new references alongside any recovery ratio.

Compatibility is not a single Boolean. A migration route \(T\) is admissible for a declared operating envelope only if it satisfies all of the following:

- **semantic adequacy:** held-out retrieval meets a preregistered non-inferiority or improvement rule relative to the appropriate reference;
- **lineage adequacy:** source and target encoders, preprocessing, normalization, metric, corpus, qrels, and implementation are content-bound;
- **generalization adequacy:** anchors used to fit \(T\) are separated from evaluation queries and documents, with transfer tests across domains or structures;
- **resource adequacy:** anchor collection, model calls, training, storage, index materialization, query latency, and rollback state are charged to the method;
- **operational adequacy:** the route can abstain when evidence is absent, untrusted, ambiguous, or below confidence.

Under this definition, a bridge that produces finite vectors but lacks trusted validation is incompatible by policy.

## 4. Methods and Experimental Record

### 4.1 Historical encoder-swap arena

The archived study replaced `sentence-transformers/all-MiniLM-L6-v2` query encoding with `all-mpnet-base-v2` while retaining a MiniLM-derived document store. Because the models do not naturally expose the same dimensionality, the arena used a deterministic seeded projection and recorded a projection checksum. This made comparisons executable while preserving the fact that projection is part of the representation lineage. It did not make the spaces semantically compatible by construction.

The SciFact campaign sampled 1,200 corpus documents and up to 100 queries. For supervised conditions, the deterministic split assigned 40 queries to anchors and 60 to evaluation. The campaign used 12 correction cycles and seeds 42, 1,337, and 7. The NFCorpus archive used the same named encoders, 0.4 anchor fraction, cycle count, and seed set. These are bounded research slices, not full BEIR evaluations.

The principal conditions were:

| Condition | Operational meaning | Scientific role |
|---|---|---|
| C0 | New/swap query encoding searches the frozen old document store | Mixed-space failure control |
| C2 | Documents are re-embedded with the original encoder | No-op and pipeline control |
| C2O | Documents are fully re-embedded with the swap encoder through the same declared projection | Target-space oracle / backfill ceiling |
| C3a | Bounded supervised adapter trained from anchor pairs | Capacity-constrained post-hoc bridge |
| C4a | Unbounded supervised adapter trained from anchor pairs | Higher-capacity post-hoc bridge |

All named conditions were intended to be evaluated on the same held-out query subset within a seed. The archive also contains budget sweeps for C3a. Those sweeps are relevant to mechanism diagnosis, but any threshold or budget choice derived from the legacy metric output is quarantined with the parent tables.

### 4.2 The metric-lineage defect and quarantine

The later audit identified a shared nDCG defect. For binary relevance at cutoff \(k\), the correct ideal denominator is computed from \(\min(k, |R_q|)\), where \(R_q\) is the complete set of positive qrels for query \(q\). The legacy helper instead used the number of positives found in the retrieved list. If a system retrieved one of two relevant documents in the top two, the legacy calculation could report 1.0 even though correct nDCG@2 is approximately 0.613. The legacy value is never smaller than the correct value when the numerator is positive and can vary in its inflation across systems.

This defect has two consequences. First, exact swap-table values and comparator orderings cannot be asserted from the stored summaries until all callers are migrated and artifacts regenerated. Second, merely recomputing aggregate means is insufficient. Accepted regeneration must bind the complete qrels population, ranking tie rule, query inclusion rule, metric implementation, input/result digests, and runner revision.

The archive’s repair protocol has corrected a local method-development builder and a wrapper whose signature already receives complete relevant-ID sets. It has not cleared the general benchmark callers or regenerated the legacy swap campaigns. The paper therefore applies the following reporting policy:

| Evidence object | Current state | Permitted inference |
|---|---|---|
| Historical swap configurations and condition definitions | Inspectable design record | The arena separated mixed, no-op, oracle, and adapter paths |
| Historical exact nDCG values and comparator ordering | `incomparable across legacy metric revisions` | Hypothesis generation only; no effect-size or promotion claim |
| Corrected metric equations and focused tests | Implemented on bounded paths | The identified denominator error is understood and locally falsifiable |
| Representation ABI and resolver tests | Current, deterministic software evidence | Declared contract and fail-closed behaviors execute as specified |
| General compatibility efficacy | Unestablished | Requires corrected regeneration and fresh held-out transfer |

### 4.3 Versioned representation ABI

The current USA Nexus Super Intelligence (XSI) implementation treats a representation as a content-addressed contract. A descriptor includes the encoder/model identifier and revision, pooling rule, normalization rule, vector dimension and dtype, distance metric, preprocessing revision and digest, training/data provenance fields, compatibility-domain identifier and digest, and code revision. Every field that can alter vector meaning participates in a stable identifier.

An index descriptor binds both document and query representation descriptors, corpus snapshot digest, document count, index algorithm and parameters, build revision, and index artifact digest. It rejects a document/query pair that does not share the exact compatibility-domain identifier and digest. Thus, two 768-dimensional float arrays are not accepted merely because their shapes match.

A bridge contract binds source and target representations, direction role, validation state, evidence digest, validation confidence, anchor and evaluation manifests, transform identity and digest, and deployment cost. Query-role bridges must declare zero-write query transformation; document-role bridges must declare a materialized-index cost. A validated state without the required evidence fields is rejected.

### 4.4 Fail-closed resolution

The semantic-cache resolver produces an explicit search plan rather than silently coercing vectors. Native search is selected only when the query representation matches the resident index contract. A reverse bridge may transform the query into the resident space. A forward bridge is deployable only when its corresponding transformed index is materialized and bound to the same corpus snapshot. Matching bridge evidence and the exact bridge contract must both appear in trusted stores.

The resolver abstains when no bridge connects the spaces, no bridge is validated, evidence or contracts are untrusted, a required materialized index is unavailable, multiple routes lack a scorer, the route scorer fails, or effective confidence falls below the configured threshold. In a focused verification on 26 August 2026, the current the representation-space unit suite and the semantic-cache-resolver unit suite suites completed with 97 passed tests and 29 passed subtests in 1.32 seconds. This is evidence of software behavior on the inspected tree; it is not retrieval-quality evidence.

## 5. Results and Exact Evidence Boundaries

### 5.1 What the record establishes

The encoder-swap record establishes that the project built the right conceptual separation for diagnosing migration. C0 asks what happens when a new query representation is compared with an old document index. C2 tests whether the re-embedding pipeline itself changes outcomes when it uses the old encoder. C2O asks whether the new representation works when both sides are migrated. C3a and C4a ask whether bounded and less-bounded supervised bridges can approximate that target from partial anchors. Because the supervised split is explicit, adapter fitting and query evaluation can in principle be separated.

The record also establishes that representation metadata must include transformations. The swap encoder and resident encoder had different native dimensionality, so the deterministic projection, seed, and checksum are part of the coordinate system. Omitting them would collapse distinct experiments under the same model names.

Finally, the current software establishes an enforceable safety invariant: undeclared cross-version search need not degrade silently. A resolver can reject or abstain when representation identity, bridge evidence, materialization, or routing confidence is missing.

### 5.2 What the record does not establish

The historical score tables do not presently establish the magnitude of mixed-space degradation, the oracle’s exact advantage, the ordering of C3a and C4a, or the amount of oracle recovery. The repository summaries describe a large qualitative oracle separation and poor adapter recovery, particularly on NFCorpus, but those descriptions descend from blocked metric artifacts. They remain motivations for regeneration, not accepted findings of this paper.

The record also does not establish that linear, low-rank, or nonlinear post-hoc transport generally fails. The campaigns use small corpus/query slices, two text encoders, two benchmark datasets, three seeds, and a particular projection/training design. A negative result under those constraints would at most reject the tested bridge within its declared budget.

No production cost claim is supported. The archive does not contain a full accounting of backfill throughput, index build time, incremental storage, bridge training calls, online latency, energy, operational complexity, or rollback cost at deployment scale. Nor does it show that a compatibility route preserves downstream RAG answer quality, fairness, calibration, or safety.

### 5.3 Scientific result of the present paper

Given the quarantine, the strongest admissible result is a design correction:

> Compatibility claims require a three-way separation among target-space quality, mixed-space failure, and bridge recovery, plus exact metric and representation lineage.

This result is methodological rather than performance-based. It defines what any valid migration benchmark must establish. An adapter loss decrease is not enough. Stable vector norms are not enough. A numerically valid similarity score is not enough. Even a retrieval improvement over the mixed-space failure condition is not enough if the bridge remains far below the full-migration oracle or loses to the old native system after costs are counted.

## 6. Discussion

### 6.1 Why full re-embedding is a control, not merely a deployment option

Backfill is often framed as the expensive baseline that compatibility methods seek to eliminate. Experimentally, it is more fundamental: it identifies the behavior of the target coordinate system. Without it, a low mixed-space score is uninterpretable, because the target encoder may not be suitable for the evaluated task. Likewise, a bridge can appear impressive by recovering from an artificially catastrophic mixed-space baseline while still underperforming both same-version systems.

The oracle should not be called an upper bound in a mathematical sense. Approximation, regularization, or ensembling could occasionally outperform full re-embedding on a finite sample. It is better understood as the complete-migration reference: the result obtained when representation mismatch is removed by construction. Promotion rules should specify whether a bridge must be non-inferior to this reference, recover a preregistered fraction of its gain, or satisfy a quality-cost Pareto condition.

### 6.2 Migration direction is a systems decision

Reverse query bridges and forward document bridges have different operational profiles. A reverse bridge can avoid corpus writes and permit immediate query-service rollout, but every query pays transformation latency and remains dependent on the old index geometry. A forward bridge can move documents toward the new space without rerunning the full encoder, but requires index materialization and may propagate transform error across the corpus. Compatibility-trained models shift cost into model development and may constrain the new model’s representational freedom. Forward-compatible side information shifts cost even earlier, into the old version’s artifact.

These alternatives should be compared as systems, not only as functions. The unit of evaluation includes stored bytes, anchor acquisition, training compute, transform throughput, index downtime, incremental consistency, rollback, and the cost of serving multiple versions during migration.

### 6.3 Local and heterogeneous bridges

A single global map assumes a stable relationship across the corpus. If encoder changes are locally structured, a mixture of transport maps, neighborhood-conditioned bridge, or typed subspace route may be more appropriate. But additional flexibility introduces routing risk. A local bridge must declare how a query selects a region, how confidence is calibrated, what happens near boundaries, and how unsupported regions abstain.

This suggests a useful research progression. Begin with an orthogonal Procrustes baseline, then compare affine and low-rank maps under matched parameter counts. Add piecewise or mixture routes only after global residual structure is demonstrated on held-out anchors. Every added router should face a no-router baseline and a misrouting stress test. A flexible model that learns the evaluation partition is not evidence of migration.

### 6.4 Provenance as a compatibility type system

The representation ABI turns common deployment metadata into a scientific type system. Model name, revision, pooling, normalization, distance, preprocessing, dtype, and projection are all semantic type parameters. Corpus snapshot and index parameters type the materialized search structure. A bridge is then an explicit conversion whose evidence and cost are part of its signature.

This approach does not prove semantic compatibility. It prevents undeclared compatibility from being assumed. That distinction is valuable. Type-safe software can still implement a poor model, but it makes category errors observable and allows the runtime to abstain before mixing unknown spaces.

## 7. Threats to Validity and Limitations

**Metric lineage.** The principal historical retrieval metric is quarantined. This is the dominant limitation and prevents quantitative conclusions from the archived swap tables. The future protocol must regenerate from complete qrels without overwriting historical artifacts.

**Scale and sampling.** The SciFact record uses 1,200 sampled documents, 100 queries, and a 40/60 anchor/evaluation split. Such slices may not reproduce full-corpus nearest-neighbor structure. NFCorpus is likewise bounded. Approximate-search behavior, rare-document coverage, and backfill cost at realistic scale are outside the scope of this study.

**Model scope.** The arena includes one MiniLM-to-MPNet transition. Other upgrades may preserve more geometry, change dimensions differently, use asymmetric query/document towers, or alter tokenization and prompting. No universal conclusion follows from one model pair.

**Projection confounding.** A seeded projection made dissimilar native dimensions executable in a common comparison surface. The projection may itself destroy or create apparent alignment. A corrected study must include direct same-dimensional pairs, learned and random projection controls, and a target-space path that is not disadvantaged by an arbitrary bottleneck.

**Anchor leakage and representativeness.** Randomly splitting queries does not guarantee that anchor documents, topics, or lexical templates are independent of evaluation structures. A complete multi-corpus evaluation must define anchor acquisition and deduplicate or cluster related items before splitting.

**Bridge capacity and optimization.** Bounded versus unbounded labels do not exhaust relevant models. Optimization failures, objective mismatch, negative sampling, or insufficient teacher signals may dominate. Each bridge requires learning-curve and parameter-matched controls.

**Benchmark validity.** SciFact and NFCorpus represent particular domains and qrel regimes. BEIR and MTEB show that embedding behavior is heterogeneous [9,10]. Migration should be tested across domain, language, query length, relevance density, and temporal slices.

**Software evidence versus scientific evidence.** Passing ABI and resolver tests shows deterministic contract behavior, not semantic retrieval compatibility. Conversely, a good offline retrieval score would not prove safe concurrency, atomic index transition, or rollback.

**Approximate indexing.** Rebuilding or transforming embeddings can alter graph-index topology and recall independently of semantic quality. Exact search should be used for core scientific comparisons, followed by separately parameterized approximate-index tests.

**Publication status.** This manuscript is an archive-authored preprint. It has not undergone external peer review, and no institutional affiliation or venue acceptance is claimed.

## 8. Falsifiable Next Protocol

We propose protocol `RM-1`, designed to produce either a defensible compatibility result or a specific rejection.

### 8.1 Frozen hypotheses

- **H1 — mismatch:** mixed-version retrieval \(M(n,o)\) is inferior to both old-native \(M(o,o)\) and target-native \(M(n,n)\) on at least two preregistered datasets.
- **H2 — target viability:** \(M(n,n)\) is non-inferior to \(M(o,o)\) within a frozen margin. If H2 fails, the upgrade is rejected independently of bridge quality.
- **H3 — bridge recovery:** at least one bridge meets the frozen non-inferiority margin to \(M(n,n)\) on held-out queries and held-out anchor clusters.
- **H4 — transfer:** any H3-successful bridge maintains the rule on an untouched dataset and seed family without retuning.
- **H5 — cost frontier:** the successful bridge reduces a declared migration-cost objective relative to full re-embedding after all model calls, anchors, storage, latency, and materialization are counted.
- **H6 — abstention:** unsupported or tampered representation pairs are rejected with zero silent mixed-space searches.

### 8.2 Experimental matrix

Evaluate at minimum:

1. old-native \((o,o)\);
2. target-native/full-reembedding \((n,n)\);
3. mixed frozen \((n,o)\);
4. original-encoder re-embedding pipeline control;
5. random orthogonal map;
6. anchor-fitted orthogonal Procrustes map;
7. affine map with matched parameter accounting;
8. low-rank map at preregistered ranks;
9. one compatibility-learning method when training access exists;
10. an abstention route with no trusted bridge.

Use exact search for the primary scientific table. Run approximate-index evaluations as a secondary systems table with fixed recall/latency parameters. Choose at least three model transitions: one same-dimensional, one different-dimensional, and one deliberately compatibility-trained transition. Include SciFact and NFCorpus for continuity plus at least two additional heterogeneous BEIR tasks. Reserve one entire task for transfer.

### 8.3 Splits, budgets, and leakage controls

Construct anchors from a training partition only. Cluster near-duplicate queries and documents before splitting so related structures cannot cross the boundary. Freeze anchor fractions, including a low-resource curve such as 0.1%, 1%, 5%, 10%, and 40%. Report absolute anchor count as well as fraction. No evaluation qrel, query text, document relevance label, or oracle ranking may tune a bridge, router, threshold, or early-stopping rule.

Match methods in two views: equal anchor/model-call budget and equal total migration cost. Report transform parameters, peak memory, training time, transform throughput, index bytes, index build time, p50/p95 query latency, and rollback storage. If a method requires the new encoder to process every document as a training target, it has consumed the dominant oracle cost and cannot claim backfill avoidance without a separate reuse argument.

### 8.5 Decision rules and stop conditions

Declare a non-inferiority margin before execution. A bridge is **accepted for further study**, not production, only if it passes H3 and H4, has no material subgroup regression under frozen checks, and lies on the quality-cost frontier. It is **rejected** if it fails the target margin, if transfer fails, or if the confidence interval crosses the harm boundary. It is **invalid** if lineage is incomplete, qrels are unavailable, evaluation influences tuning, artifacts cannot be bound to one revision, or historical outputs would be overwritten.

Stop the campaign if target-native quality fails H2; continuing to optimize a bridge would answer the wrong question. Stop and abstain if a runtime sees an unknown representation or untrusted bridge. Preserve all null and negative results.

The protocol falsifies the broad migration hypothesis if no method achieves target-space non-inferiority plus net cost advantage across transfers. It falsifies the need for a learned bridge for a particular transition if a simple orthogonal control performs equivalently. It falsifies safe backfill avoidance if apparent recovery vanishes after complete metric repair or cost accounting.

## 9. Conclusion

Dense retrieval model upgrades are not ordinary parameter replacements. They migrate a query service and a materialized corpus index between coordinate systems. The dangerous failure mode is silent: dimensions match, vectors are finite, similarity scores look plausible, and the system continues serving semantically invalid comparisons.

The USA Nexus Super Intelligence (XSI) encoder-swap record offers a useful methodological skeleton—mixed-space, pipeline, full-reembedding oracle, and supervised bridge conditions—but its historical score tables are blocked by a metric-lineage defect. This paper therefore makes no performance claim from those numbers. Its defensible contribution is an evidence standard: evaluate the target representation independently, compare bridges with the complete migration oracle, charge their full resource budget, bind every semantic coordinate parameter, and abstain when compatibility evidence is absent.

Representation migration may eventually support safe backfill reduction. It may also reveal that a complete rebuild is the only trustworthy option for many unconstrained encoder swaps. A rigorous protocol must be capable of returning either answer.

## Availability

This manuscript (`manuscript.md`), its typeset PDF (`paper.pdf`), BibTeX citation record (`citation.bib`), and the cohort scope-and-boundary summary ledger (`results/RESULTS.md` and JSON index) are openly archived under the Apache-2.0 License in the USAXSI Public Research repository (https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-08-26_dense-retrieval-and-evidence-substrates) and on the canonical USA Nexus Super Intelligence research portal (https://usaxsi.com/research/papers/representation-migration/). Internal exploratory runner scripts and historical intermediate working snapshots not required to inspect the reported specifications and summary metrics are omitted from this public archive.

## 11. Ethics and Broader Impact

Representation migration affects which evidence a retrieval system exposes to users and downstream models. Silent incompatibility can suppress relevant documents, distort rankings, or produce uneven failures across domains, languages, and populations. In retrieval-augmented generation, those errors can propagate into unsupported outputs while remaining difficult to diagnose.

Compatibility mechanisms also create governance risks. A learned bridge can conceal an obsolete index, and a permissive router can normalize use of unvalidated representations. The recommended fail-closed behavior may temporarily reduce availability, but it prevents an unknown coordinate conversion from masquerading as evidence. Evaluation should include subgroup and domain slices, and deployments should preserve rollback, version disclosure, and audit logs. This work uses public benchmark records and repository artifacts; it introduces no human-subject data collection.

## 12. Acknowledgments and Status Declaration

This manuscript synthesizes a public experimental record created across multiple USA Nexus Super Intelligence (XSI) sessions. The author line denotes the archive and does not imply an academic institution, funded laboratory, or credential claim. External contributors, funding, conflicts of interest, and individual authorship order must be supplied before submission to a venue that requires them.

The paper is a non-peer-reviewed preprint. The representation-migration thesis is a research lead. The metric repair and compatibility regeneration described in Section 8 are proposed work, not completed evidence.

## References

[1] Nils Reimers and Iryna Gurevych. 2019. “Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.” *Proceedings of EMNLP-IJCNLP 2019*, 3982–3992. DOI: [10.18653/v1/D19-1410](https://doi.org/10.18653/v1/D19-1410).

[2] Vladimir Karpukhin, Barlas Oğuz, Sewon Min, Patrick Lewis, Ledell Wu, Sergey Edunov, Danqi Chen, and Wen-tau Yih. 2020. “Dense Passage Retrieval for Open-Domain Question Answering.” *Proceedings of EMNLP 2020*, 6769–6781. DOI: [10.18653/v1/2020.emnlp-main.550](https://doi.org/10.18653/v1/2020.emnlp-main.550).

[3] Yu. A. Malkov and D. A. Yashunin. 2020. “Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs.” *IEEE Transactions on Pattern Analysis and Machine Intelligence* 42(4): 824–836. DOI: [10.1109/TPAMI.2018.2889473](https://doi.org/10.1109/TPAMI.2018.2889473); arXiv: [1603.09320](https://arxiv.org/abs/1603.09320).

[4] Yantao Shen, Yuanjun Xiong, Wei Xia, and Stefano Soatto. 2020. “Towards Backward-Compatible Representation Learning.” *Proceedings of CVPR 2020*. [CVF Open Access](https://openaccess.thecvf.com/content_CVPR_2020/html/Shen_Towards_Backward-Compatible_Representation_Learning_CVPR_2020_paper.html); arXiv: [2003.11942](https://arxiv.org/abs/2003.11942).

[5] Qiang Meng, Chixiang Zhang, Xiaoqiang Xu, and Feng Zhou. 2021. “Learning Compatible Embeddings.” *Proceedings of ICCV 2021*, 9939–9948. [CVF Open Access](https://openaccess.thecvf.com/content/ICCV2021/html/Meng_Learning_Compatible_Embeddings_ICCV_2021_paper.html).

[6] Vivek Ramanujan, Pavan Kumar Anasosalu Vasu, Ali Farhadi, Oncel Tuzel, and Hadi Pouransari. 2022. “Forward Compatible Training for Large-Scale Embedding Retrieval Systems.” *Proceedings of CVPR 2022*, 19386–19395. [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2022/html/Ramanujan_Forward_Compatible_Training_for_Large-Scale_Embedding_Retrieval_Systems_CVPR_2022_paper.html); arXiv: [2112.02805](https://arxiv.org/abs/2112.02805).

[7] Weihua Hu, Rajas Bansal, Kaidi Cao, Nikhil Rao, Karthik Subbian, and Jure Leskovec. 2022. “Learning Backward Compatible Embeddings.” arXiv: [2206.03040](https://arxiv.org/abs/2206.03040).

[8] Tan Pan, Furong Xu, Xudong Yang, Sifeng He, Chen Jiang, Qingpei Guo, Feng Qian, Xiaobo Zhang, Yuan Cheng, Lei Yang, and Wei Chu. 2023. “Boundary-Aware Backward-Compatible Representation via Adversarial Learning in Image Retrieval.” *Proceedings of CVPR 2023*, 15201–15210. [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2023/html/Pan_Boundary-Aware_Backward-Compatible_Representation_via_Adversarial_Learning_in_Image_Retrieval_CVPR_2023_paper.html); arXiv: [2305.02610](https://arxiv.org/abs/2305.02610).

[9] Nandan Thakur, Nils Reimers, Andreas Rücklé, Abhishek Srivastava, and Iryna Gurevych. 2021. “BEIR: A Heterogeneous Benchmark for Zero-Shot Evaluation of Information Retrieval Models.” *NeurIPS 2021 Datasets and Benchmarks*. arXiv: [2104.08663](https://arxiv.org/abs/2104.08663).

[10] Niklas Muennighoff, Nouamane Tazi, Loïc Magne, and Nils Reimers. 2023. “MTEB: Massive Text Embedding Benchmark.” *Proceedings of EACL 2023*, 2014–2037. DOI: [10.18653/v1/2023.eacl-main.148](https://doi.org/10.18653/v1/2023.eacl-main.148); arXiv: [2210.07316](https://arxiv.org/abs/2210.07316).

[11] Kalervo Järvelin and Jaana Kekäläinen. 2002. “Cumulated Gain-Based Evaluation of IR Techniques.” *ACM Transactions on Information Systems* 20(4): 422–446. DOI: [10.1145/582415.582418](https://doi.org/10.1145/582415.582418).

[12] Mikel Artetxe, Gorka Labaka, and Eneko Agirre. 2017. “Learning Bilingual Word Embeddings with (Almost) No Bilingual Data.” *Proceedings of ACL 2017*, 451–462. DOI: [10.18653/v1/P17-1042](https://doi.org/10.18653/v1/P17-1042).

[13] Yova Kementchedjhieva, Sebastian Ruder, Ryan Cotterell, and Anders Søgaard. 2018. “Generalizing Procrustes Analysis for Better Bilingual Dictionary Induction.” *Proceedings of CoNLL 2018*, 211–220. DOI: [10.18653/v1/K18-1021](https://doi.org/10.18653/v1/K18-1021).

[14] João Gama, Indrė Žliobaitė, Albert Bifet, Mykola Pechenizkiy, and Abdelhamid Bouchachia. 2014. “A Survey on Concept Drift Adaptation.” *ACM Computing Surveys* 46(4), Article 44. DOI: [10.1145/2523813](https://doi.org/10.1145/2523813).
