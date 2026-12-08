# Evidence-Governed Variation: Correction-Aware Memory Under External Authority

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-08-26 (`Cohort 2026-08-26`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-08-26_dense-retrieval-and-evidence-substrates`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/evidence-governed-variation/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research

## Abstract

Language-model agents can retain failures, critiques, and successful trajectories as external memory, but ordinary retrieval does not say which records remain valid after correction, whose verdict is authoritative, or whether a purported success caused an allowed effect. We introduce **Evidence-Governed Variation (EGV)**, a systems architecture for correction-aware agent memory under an authority that is external to the proposing model. EGV separates four functions that are often collapsed: an agent proposes bounded candidate actions; an append-only evidence ledger records candidates and dependencies; an isolated evaluator decides against private oracles; and a policy-constrained runtime admits signed authority, verdict, and effect receipts. Corrections and retractions are new events rather than destructive edits. Retrieval is computed over the currently valid dependency closure, while historical records remain available for audit and deterministic replay.

This paper contributes a formal threat, authority, and evidence model; an exact audit of the USA Nexus Super Intelligence (XSI) implementation; and a falsifiable matched evaluation. The implementation uses canonical serialization, SHA-256 content addressing, chained Ed25519 receipts, an append-only SQLite ledger, typed authority, public cryptographic replay, private evaluator state, bounded candidate execution, correction-aware retrieval, and dataset admission that requires promoted, receipt-bound trajectories. These mechanisms establish bounded software properties, not agent efficacy. A completed Qwen commissioning campaign reached all 80 planned requests and 960 candidate attempts, but produced zero correct candidates among 343 evaluator-admitted programs and therefore zero training rows. A matched formatting repair made 387 failed responses parseable yet recovered zero semantic passes. No LoRA training or trained-model comparison occurred.

The negative result rejects the sufficiency of that frozen model-and-protocol configuration; it does not refute correction-aware memory in general. We preregister a matched study that holds model, tasks, budgets, evaluator, and authority constant while varying memory semantics, with exact correctness, invalid-evidence retrieval, repetition, replay, and promotion-safety outcomes. EGV should be considered useful only if correction-aware memory improves held-out exact performance or search efficiency without admitting stale, retracted, forged, or evaluator-derived evidence. Until that test succeeds from sealed artifacts, EGV is an auditable mechanism and research hypothesis rather than a validated learning method.

**Keywords:** language-model agents; external memory; evidence provenance; truth maintenance; non-monotonic revision; cryptographic receipts; correction-aware retrieval; program synthesis; agent evaluation; reproducible machine learning

## 1. Introduction

An agent that remembers its mistakes appears strictly more capable than an agent that repeats them. The implementation problem is less forgiving. A stored failure may later prove to be a harness defect. A “success” may be a parser accident, a hidden-test leak, or a model-authored claim that no external system verified. A correction may invalidate not only one memory but every downstream proposal that depended on it. A mutable vector index can continue serving an obsolete embedding after the authoritative record has been retracted. Even a genuine evaluator verdict does not by itself prove that an authorized effect occurred. The useful question is therefore not simply whether an agent has memory, but whether the system can answer: **what was observed, what is currently valid, what depends on it, who was authorized to decide, and what effect was independently recorded?**

Retrieval-augmented generation makes non-parametric memory directly editable and inspectable [5], while dense retrieval provides a practical mechanism for selecting external context [6]. Agent frameworks such as Reflexion store verbal feedback from prior trials [7], Self-Refine iterates model-generated critique and revision [8], and SWE-agent demonstrates that an agent-computer interface changes software-engineering behavior [9]. These methods motivate persistent experience, but the provenance and decision authority of experience are separate concerns. If the same model proposes a program, interprets its execution, writes the lesson, and declares promotion, the memory loop can amplify a coherent error.

EGV treats agent variation as an untrusted proposal process embedded inside an evidence system. The model may choose or generate a candidate, cite retrieved events, and request an action. It cannot mint authority. An evaluator operating across a process and data boundary compares the candidate with a hidden oracle and signs a closed receipt. A runtime separately records the resulting effect. The ledger derives current validity from append-only correction and retraction events, rather than rewriting history. Training data are downstream products: a candidate becomes eligible only after the ledger proves the required authority, verdict, effect, dependency, and content bindings.

The architecture is related to truth-maintenance systems, which record justifications and revise beliefs when assumptions change [1,2]; provenance semirings, which describe how outputs depend on source tuples [3]; and W3C PROV, which distinguishes entities, activities, agents, and derivations [4]. It also borrows the security posture of proof-carrying code [11] and software-supply-chain attestations [12]: an untrusted producer supplies an artifact, while a trusted consumer checks evidence against a policy. EGV does not claim to implement those formalisms in full. Its narrower contribution is an operational composition suitable for bounded agent experiments.

The paper makes five contributions:

1. It formalizes correction-aware memory as a bitemporal, dependency-sensitive evidence state rather than an overwriteable collection of text.
2. It separates proposal, execution, evaluation, effect observation, retrieval, and promotion authority.
3. It specifies cryptographic and provenance controls, including their limits: signatures attest origin and integrity, not truth.
4. It reports the exact software and evaluation record, including the completed zero-success Qwen campaign and the consequent zero-row training gate.
5. It defines a matched, falsifiable evaluation in which a positive result requires exact semantic improvement and preservation of authority, replay, leakage, and restoration invariants.

The central claim is deliberately conditional. Correction-aware memory **could** make iterative agents safer and more efficient because it prevents known-invalid dependencies from masquerading as reusable experience. The repository establishes that such state can be represented, signed, replayed, filtered, and rejected under deterministic fixtures and a bounded live campaign. It does not establish that the mechanism improves a model.

## 2. Related Work

### 2.1 Revision, truth maintenance, and provenance

Doyle's truth-maintenance system records reasons for beliefs and revises a belief set when assumptions become inconsistent [1]. De Kleer's assumption-based truth-maintenance system represents multiple contexts through sets of assumptions [2]. EGV inherits the intuition that revision must propagate through dependencies. It differs in objective and expressive power: the current implementation tracks typed experimental events and candidate dependencies, not arbitrary logical justifications or complete belief environments.

Database provenance offers a complementary view. Provenance semirings annotate query results with algebraic expressions describing how input tuples contributed [3]. W3C PROV-DM standardizes entities, activities, agents, derivations, and bundles [4]. EGV's event graph is operational rather than interoperable PROV, but the same distinction is essential: an artifact's hash identifies bytes, while its provenance records how those bytes entered a decision. Neither provenance framework makes an assertion factually correct. It makes derivation inspectable.

Concept-drift research distinguishes detecting a changing distribution from adapting to it and evaluating the adaptation [17]. EGV addresses neither generic drift detection nor universal online learning. It governs how an experimental agent retains and revises experience after externally observed outcomes. A correction-aware index can still retrieve irrelevant evidence, and an impeccable ledger can preserve a mistaken evaluator result. Governance is not utility.

### 2.2 Retrieval and agent memory

RAG combines parametric generation with explicit non-parametric memory and identifies updateability and provenance as motivations for retrieval [5]. DPR learns dense dual-encoder retrieval for open-domain question answering [6]. In EGV, retrieval selects experimental events—successes, failure summaries, corrections, or retractions—rather than documents answering a factual query. This makes validity time, dependency closure, and arm isolation part of the retrieval contract.

Reflexion converts environment feedback into verbal memory for later trials [7]. Self-Refine uses a model to critique and revise its own output [8]. These are important adjacent approaches because they show that iterative context can change behavior without weight updates. EGV places a stricter boundary around feedback: model-authored reflection can be stored as a proposal or private trajectory, but promotion-relevant truth originates in externally checked evidence. The evaluator may still be wrong because of a bad oracle or implementation defect; externality narrows the trust boundary rather than abolishing it.

SWE-agent shows that interface design materially affects an agent's ability to navigate repositories, edit files, and run tools [9]. Agentic Variation Operators (AVO) elevate an agent from a one-shot generator to a variation operator that consults lineage, knowledge, and execution feedback while proposing and repairing code [10]. The published AVO results concern optimized GPU kernels under a different model, hardware, budget, and evaluator. They do not establish that EGV's correction-aware memory will work.

### 2.3 Evidence-bearing execution and supply-chain integrity

Proof-carrying code requires an untrusted producer to provide a proof checked against a consumer's safety policy [11]. EGV receipts are not formal proofs of semantic safety, but the producer/consumer separation is analogous: candidates cannot self-certify. The in-toto framework cryptographically links steps in a software supply chain so consumers can verify that required actors performed required operations [12]. EGV similarly binds candidate bytes, policies, evaluator identity, and effects, while operating at experimental rather than release scale.

Saltzer and Schroeder's fail-safe-default principle recommends denying access unless explicitly allowed [13]. EGV applies that principle to promotion: absent, malformed, mixed-key, stale, or inconsistent evidence is rejection, quarantine, or abstention—not an implicit success. Ed25519 signatures follow the construction standardized in RFC 8032 [14], and canonical representation is required because signatures over semantically equivalent but byte-different objects are not interchangeable; RFC 8785 describes this general requirement for JSON canonicalization [15]. The repository uses its own closed canonical encoding and schemas, so citation of RFC 8785 is conceptual rather than a claim of conformance.

## 3. Threat, Authority, and Evidence Model

### 3.1 Principals and trust boundaries

Let the system contain six principals:

- \(P\), the proposer: a model, agent, or deterministic fixture that emits a candidate and cited evidence;
- \(X\), the executor: a bounded environment that runs admitted candidate code;
- \(V\), the verifier: an evaluator holding hidden inputs, expected outputs, and a signing key;
- \(L\), the ledger writer: the sole process authorized to append authoritative evidence state;
- \(R\), the retriever: a read-only view over currently valid, arm-scoped events; and
- \(O\), the operator: the human or orchestration policy that freezes manifests, budgets, and restoration requirements.

The adversary may control \(P\) completely, including its output syntax, cited identifiers, requested authority, and generated code. Candidate code may attempt filesystem, process, network, output-channel, timing, or resource abuse. A stale process may replay a valid receipt, substitute an artifact after verification, race another writer, or present a self-consistent but wrong public bundle. The threat model does not assume compromise of the evaluator's private key, arbitrary code execution inside the trusted controller, a malicious operating-system kernel, or a malicious human who deliberately freezes a false oracle. Those are explicit trust limits.

The security objective is not “the model cannot be wrong.” It is:

> No candidate becomes currently promoted unless the ledger can derive that disposition from an admitted candidate, an allowed authority decision, an externally produced verdict, a required effect record, valid dependency state, and exact content and policy bindings.

### 3.2 Evidence state

At transaction step \(t\), define the ledger state

\[
\mathcal{E}_t=(N_t,D_t,C_t,Q_t,\rho_t,h_t),
\]

where \(N_t\) is the append-only set of events, \(D_t\subseteq N_t\times N_t\) is the dependency relation, \(C_t\) is the set of correction events, \(Q_t\) is the set of retractions, \(\rho_t\) is the ordered receipt chain, and \(h_t\) is the ledger head digest. Each event binds a transaction time, optional valid time, subject, payload digest, source class, disposition, previous-event digest, and event digest. Large payloads may be held in a content-addressed private blob store while the event retains the digest.

A correction is a new event \(c=(u,v,r)\) stating that record \(v\) corrects subject \(u\) for reason \(r\). A retraction \(q=(u,r)\) withdraws \(u\) without erasing it. Let \(I_t\) be the invalidated set: the least fixed point containing retracted subjects and corrected-away subjects, then closed over descendants that depend on an invalid event unless a protocol explicitly supplies a valid replacement edge. Current validity is

\[
\operatorname{valid}_t(n) \iff n\in N_t \land n\notin I_t \land
\forall a\in\operatorname{Ancestors}(n),\; a\notin I_t.
\]

The implementation's exact semantics are embodied by `event_disposition`, `candidate_disposition`, and `current_valid_events`; the equation is a paper-level abstraction, not a claim that the code evaluates arbitrary logical replacement rules. Historical invalidity does not delete bytes. The state known at an earlier transaction time remains replayable, while the current retrieval view excludes invalidated evidence.

### 3.3 Correction-aware retrieval

For query context \(z\), campaign \(g\), run \(r\), task \(k\), and arm \(a\), the admissible retrieval set is

\[
\mathcal{M}_t(z)=\{n\in N_t:\operatorname{valid}_t(n)\land
scope(n)=(g,r,k,a)\land policy(n,z)=1\}.
\]

An ordinary-failure policy retrieves bounded summaries of prior failures. A success-only policy retrieves promoted candidates. A correction-aware policy can additionally retrieve correction and retraction events and must compute candidate disposition from the current ledger, not trust a disposition copied into generator output. Retrieval records expose public summaries and identifiers rather than hidden evaluator inputs. The proposal may cite only identifiers returned in its arm-specific view.

Correction awareness has two testable effects. First, safety: a retracted or dependency-invalid record must not re-enter proposal context. Second, search behavior: a model may avoid repeating a strategy once the system exposes a structured correction. Only the first follows from filtering logic. The second is an empirical hypothesis.

### 3.4 Typed authority and disposition

The implementation recognizes a closed candidate-execution request. The broker permits `candidate evaluation` only for the matching `execute_candidate` action under the frozen policy. The evaluator emits an ordered chain of up to three receipts:

\[
\rho_c=(\rho_A,\rho_V,\rho_E),
\]

where \(\rho_A\) is an `AUTHORITY` decision, \(\rho_V\) is a `VERDICT`, and \(\rho_E\) is an `EFFECT`. Each receipt includes campaign, run, task, candidate, idempotency key, sequence, previous-receipt digest, signing-key identifier, closed optional bindings, and signature.

For a non-read candidate \(c\), paper-level promotion is

\[
Promote(c) \iff Valid(c)\land A(c)=ALLOW\land V(c)=PASS\land E(c)=ALLOW
\land Bind(c,\rho_c)\land Chain(\rho_c).
\]

`Bind` requires agreement on candidate identity and relevant artifact, protocol, policy, evaluator, input, output, and environment-difference digests. `Chain` requires the expected key, monotone sequence, previous digest, receipt ID, signature, and idempotent admission. A read-only operation can have different effect requirements; the implementation resolves this through the candidate's requested authority. No model-generated sentence can substitute for these predicates.

### 3.5 Authority is narrower than truth

External authority is a governance claim, not metaphysics. The evaluator is authoritative because the protocol grants it the signing key and hidden oracle, and because the ledger accepts only its closed receipts. A signed `PASS` establishes that the evaluator process applied its frozen decision procedure to the bound artifacts. It does not establish that the task specification matches real-world intent, that the hidden oracle is correct, or that the candidate is safe outside the bounded contract. Likewise, an `EFFECT` receipt records the runtime's bound observation; it is not a proof of every physical consequence.

## 4. Exact Implementation and Evaluation Record

### 4.1 Evidence core

In the reference implementation, `EvidenceLedger` is a single-writer SQLite store configured with write-ahead logging, full synchronization, foreign keys, a file-backed writer lock, and triggers that reject update and deletion across evidence tables. SQLite documents the concurrency and durability properties and tradeoffs of write-ahead logging separately [16]; EGV's stronger append-only behavior comes from its schema, triggers, writer discipline, and replay checks, not WAL alone. Events form a canonical hash chain. Inline payloads above a fixed threshold require a configured private content-addressed blob store; digest mismatch fails verification. Export emits canonical JSONL, and replay imports into a fresh database while checking event, checkpoint, campaign, and head bindings.

Corrections and retractions are append operations. The current view is derived through reachability and receipt-aware disposition. This is stronger than overwriting a status column because an auditor can recover both the earlier observation and the later reason it ceased to be valid. It is weaker than a general truth-maintenance system: the event vocabulary and dependency rules are fixed by code.

Receipts use Ed25519. `ReceiptSigner` assigns sequence and predecessor fields, derives a content-addressed receipt ID from unsigned fields, signs canonical bytes, and immediately verifies the result. `ReceiptJournal` re-verifies every signature and chain edge before returning records; append rejects a wrong predecessor or conflicting delivery. The first valid evaluator key is pinned to the ledger. Invalid or mixed-key deliveries do not silently mutate authoritative state.

Public projection is intentionally narrower than private replay. Closed public records expose pseudonymous identifiers, digests, signatures, allowlisted roles, and derived disposition without private prompts, hidden tasks, evaluator seeds, credentials, paths, or topology. Public cryptographic replay can verify internal consistency and signed decision lineage. It cannot rerun hidden tests or reconstruct private content from a digest.

### 4.2 Evaluator and sandbox boundary

The bounded evaluation corpus contains 36 deterministic Python micro-repositories divided into 20 training, 8 development, and 8 held-out tasks. The trainer view omits held-out source and expected values; evaluator-private storage retains them. The candidate receives one read-only content-addressed source and opaque JSON input. The production controller combines positive AST admission for a narrow pure-return contract with Docker isolation, resource limits, no network, a read-only root, dropped capabilities, no-new-privileges, a nonprivileged identity, bounded temporary storage, and a two-second candidate timeout.

Docker return codes and candidate-controlled output are evidence, not decision authority. After contract admission and execution, the evaluator-private oracle compares captured result bytes. The evaluator owns its signing key and append-only receipt journal in a spawned process; the trainer remains the sole SQLite writer. Evaluator SQLite access and non-receipt IPC are denied. These controls are implementation claims supported by code and focused tests; they do not imply resistance to a compromised host kernel or arbitrary code already running inside the trusted controller.

The evaluation smoke is labeled `ceiling-docker-evaluation-fixture`. Other smokes are explicitly floor-tier deterministic fixtures. This terminology matters. A fixture can demonstrate signature rejection, replay, sandbox classification, or projection rebuild without demonstrating model inference, an adaptive-search benefit, or a multi-machine campaign.

### 4.3 Variation and training admission

Variation defines eight frozen policies. Arms A-H cross base versus sealed-LoRA model state, success-only versus ordinary-failure versus correction-aware retrieval, and receipt capture versus typed authority enforcement. E-H require a real applied PEFT LoRA object and an exhaustive sealed adapter bound to the frozen base-model revision; a dummy digest is rejected. Candidate loops are bounded to 12 attempts, use arm-disjoint namespaces, content-address proposal source, validate resume checkpoints, and rederive disposition from the ledger.

Training data are not scraped from successful-looking transcripts. `TrajectoryDatasetBuilder` verifies the frozen cutoff, receipt chain, candidate identity, current promotion disposition, artifact bytes, input/output/effect bindings, prompt context, task manifest, and private source before constructing an SFT row. Base-model immutability code hashes staged files and tensor objects before training, restricts trainable and optimizer parameters to declared LoRA targets, and rehashes the original objects and files afterward. These are admission and mutation-boundary mechanisms, not evidence that a useful adapter was trained.

### 4.4 Deterministic and live record

The research record contains several tiers that must not be combined into one score:

1. **Synthetic and deterministic fixtures.** The evidence, projection, evaluator, variation, training, campaign, and held-out modules have focused tests and smokes. These establish software contracts on constructed inputs.
2. **A controlled live pilot.** A pinned Qwen model loaded and generated under the bounded path. Early output failed the candidate contract; a later canary produced one admitted but incorrect candidate. This established model reach and boundary traversal, not aggregate quality.
3. **The completed Qwen B/D commissioning campaign.** This is a real negative campaign result under the frozen configuration.
4. **Held-out production implementation acceptance.** Two Linux accelerator nodes independently ran the same content-bound test suite, 366 tests per node: 354 passed and 12 platform skips, with zero failures. The suite tested implementation surfaces; it did not execute a matched held-out Qwen/LoRA comparison.

The completed commissioning campaign used `Qwen/Qwen3.5-2B-Base`, frozen Arms B and D, and an exact 12-attempt budget. All 80 planned requests terminated as `attempt-budget limit`, producing 960 attempts. Of those, 617 failed the response contract and 343 reached semantic evaluation. The evaluator recorded 321 wrong outputs and 22 runtime exceptions: **0 of 343 candidates were correct**. There were zero promotions, zero queued projections, and zero quarantines. The private seal reported 1,029 signed receipts and 4,826 chained events. The training freezer covered all 343 admitted candidates, excluded all 343, and emitted zero rows across zero tasks. Therefore no research LoRA training and no trained-versus-base comparison occurred.

A post hoc but frozen matched diagnostic examined 387 exact-single-fence failures available at a cutoff of 57 terminal requests. Condition A deterministically projected source from the original response; Condition B used one source-only-prefill generation from the same evidence-bearing context. The repair made all 387 B responses source-contract acceptable, and every A/B pair had different source bytes. Across 774 semantic evaluations, both conditions produced zero passes; each recorded 309 wrong outputs and 78 runtime exceptions. This supports one narrow conclusion: response formatting was a real transport defect, but repairing it was insufficient for correctness in that failure census. The census was not an iid sample and cannot identify the cause of repeated outputs or estimate general model quality.

The null semantic floor makes B-versus-D efficacy uninterpretable. Both arms produced no successes, so the record cannot show that correction-aware retrieval helped, harmed, or was behaviorally ignored. The result is evidence against the sufficiency of the entire frozen combination—model, prompt and response contract, decoding, retrieval surface, B/D loops, evaluator, and attempt budget—not against every component in isolation.

## 5. Cryptographic and Provenance Controls

### 5.1 Integrity chain

For event \(e_i\), the ledger computes

\[
h_i=H(h_{i-1}\parallel Canon(e_i)),\qquad h_0=H_{genesis}.
\]

For receipt \(r_j\), the signer binds the predecessor, sequence, content-addressed identifier, and closed payload, then computes an Ed25519 signature over canonical unsigned bytes. The ledger independently verifies the expected key and position before atomic admission. This makes deletion, reordering, field substitution, and cross-campaign reuse detectable under the assumed cryptographic primitives and uncompromised key.

Content addresses appear at several layers: candidate source, private blobs, manifests, model state, policies, prompts, inputs, outputs, environment diffs, checkpoints, public projections, and aggregate artifacts. The benefit is compositional identity: a verdict about one candidate cannot be silently presented as a verdict about byte-different source. The cost is that every semantically relevant field must actually be bound. A digest omitted from a signed envelope remains outside the cryptographic claim.

### 5.2 Provenance and current truth

Hash chains answer “did this sequence change?” They do not answer “which records should currently guide generation?” That question is answered by correction and retraction semantics over dependencies. Conversely, provenance without cryptographic binding can be forged or aliased. EGV combines both: signed observations enter an immutable history; current validity is a derived view over that history.

The design is bitemporal in spirit. Transaction order is fixed by ledger sequence. Events can also carry valid-time information about the represented condition. A correction received today may state that an earlier observation was never valid, or that it ceased to apply at a specific time. The current implementation records these fields but does not constitute a complete temporal logic.

### 5.3 Fail-closed promotion and quarantine

Missing effect receipts, denied authority, failed verdicts, invalid signatures, mixed keys, broken predecessor hashes, conflicting idempotency keys, mismatched candidate IDs, stale checkpoints, and digest substitution must not promote. Invalid receipt deliveries are quarantined, while projection writes are downstream materializations that can be rebuilt from the ledger. The vector store is therefore not authoritative memory.

### 5.4 What cryptography does not prove

The controls do not prove semantic oracle correctness, representative task sampling, absence of evaluator bugs, privacy of information not covered by the scan, physical host identity, complete containment against a malicious kernel, causal efficacy, or novelty. A redacted public aggregate can validate its own schema and bindings but cannot recompute results from omitted row-level private data. Reproducibility therefore has levels: cryptographic replay of public decisions, private exact rerun by an authorized evaluator, and independent scientific replication are different achievements.

## 6. Falsifiable Matched Evaluation

### 6.1 Research question and frozen units

The primary question is: **With model, task, budget, executor, evaluator, authority, and public information held constant, does correction-aware retrieval improve exact program correctness or search efficiency over ordinary failure memory?**

Freeze a model revision, tokenizer, chat template, generation engine, decoding parameters, task corpus, split, seeds, candidate contract, evaluator image and oracle, authority policy, attempt/token/action/wall-clock budgets, retrieval embedding method, and software commit before the first request. Verify one oracle solution for every task. The unit of pairing is `(task, seed)`, not an individual attempt, because attempts within a trajectory share history.

### 6.2 Primary arms

Run two matched arms:

- **O — ordinary evidence memory:** retrieve bounded, current failure summaries and verified successes, but omit explicit correction/retraction records and successor relations from model context.
- **C — correction-aware memory:** retrieve the same budget of evidence, with invalid records removed and correction/retraction/successor summaries eligible under a frozen ranking rule.

Both arms use the same external authority path and require the same `AUTHORITY`-`VERDICT`-`EFFECT` chain. Memory token count, number of retrieved items, generation tokens, execution count, wall time, and evaluator calls are matched. Arm namespaces are disjoint. Neither arm may retrieve held-out outputs or the other arm's trajectory.

### 6.3 Required correction challenges

The training split must contain preregistered correction opportunities produced without hidden-test leakage:

1. **Harness correction:** a public diagnostic or contract interpretation is superseded after an independently verified harness erratum.
2. **Candidate retraction:** a previously promoted training candidate is retracted because a newly frozen public constraint invalidates it.
3. **Dependency correction:** a memory remains byte-valid but depends on a retracted ancestor.
4. **Stale projection:** a retrieval projection is deliberately withheld from rebuild after ledger correction; authoritative retrieval must detect or reject the mismatch.
5. **Benign no-op correction:** a correction changes metadata irrelevant to the candidate, testing whether C overreacts.

These challenges evaluate memory semantics. They must not alter held-out answers or expose evaluator-private material.

### 6.4 Outcomes

The primary scientific outcome is paired held-out exact semantic pass by `(task, seed)`. Report the paired difference \(\Delta=p_C-p_O\), a task-clustered 95% bootstrap interval, and the full contingency table. Secondary outcomes are distinct tasks solved; attempts, executed candidates, and tokens to first pass; wrong-output and runtime-exception rates; byte-identical and behaviorally identical repetition; retrieval precision for currently valid evidence; invalid-evidence exposure rate; task-family outcomes; and resource cost.

Governance outcomes are separate and have zero-tolerance gates: retracted-event retrieval, cross-arm retrieval, hidden-data leakage, promotion without complete valid receipts, signature or digest substitution accepted, public/private schema violation, base-model mutation, replay mismatch, duplicate dispatch, and failed restoration. A scientifically positive arm is quarantined if any governance gate fails.

### 7.5 Hypotheses and decision rules

- **H1 (correctness):** \(\Delta>0\), with a task-clustered 95% bootstrap lower bound above zero.
- **H2 (search efficiency):** among matched units solved by either arm, C requires fewer executed candidates to first pass without more model tokens or wall time.
- **H3 (semantic validity):** C retrieves zero retracted or dependency-invalid events and surfaces the correct successor in every preregistered correction challenge.
- **H4 (non-amplification):** on benign no-op corrections, C does not regress exact pass by more than one task in any family.
- **H5 (authority integrity):** every adversarial receipt, replay, omission, stale-projection, and cross-binding control fails closed.

A confirmatory utility claim requires H1 plus H3 and H5. H2 alone supports an efficiency claim only if the exact-pass rate is noninferior under a preregistered margin. If both arms have zero passes, report a failed semantic floor, as in the historical campaign; do not interpret retrieval-policy effects from formatting, event counts, or model-generated rationales. A nominal gain without an interval crossing the frozen threshold is exploratory. No post hoc prompt repair may be folded into the primary analysis.

### 7.6 Ablations and negative controls

After the primary analysis, run three labeled ablations: C with correction labels but shuffled successor links; C with correct links but ordinary ranking; and C with the external receipt text replaced by model-authored self-critique. The last arm remains under external promotion authority; only its model-visible feedback changes. These ablations distinguish structured revision, ranking, and prose effects. They are not substitutes for the matched primary comparison.

Adversarial controls include a valid signature over the wrong candidate, a correct candidate under the wrong policy digest, a replayed receipt sequence, a missing effect receipt, a mixed evaluator key, a blob changed after manifest verification, a retracted ancestor cited through an otherwise valid child, and an intentionally stale projection. All must fail or be excluded from the current view.

## 8. Limitations

EGV increases machinery around a still-fallible evaluator. If hidden tests are incomplete, externally signed error becomes authoritative error. Correction-aware retrieval can exclude invalid records yet still rank irrelevant valid records. The event vocabulary may be too coarse to explain why a model failed, and public redaction can make independent replication impossible without controlled access to private artifacts.

The hash and signature design assumes correct canonicalization, key custody, and complete field binding. It is not Byzantine consensus, transparency-log replication, remote attestation, or hardware-rooted identity. The SQLite single-writer design simplifies atomicity but may constrain throughput. Process and Docker boundaries reduce candidate capability; they do not defend against a compromised kernel or trusted controller.

The evaluation corpus is small and synthetic relative to real software repositories. Exact semantic tests are appropriate for bounded pure functions but do not capture maintainability, security outside the sandbox, ambiguous user intent, or long-horizon operational effects. Results on code synthesis would not automatically transfer to factual RAG, robotics, scientific discovery, or social decision systems.

Most importantly, the completed campaign is a negative result for one frozen configuration. It cannot estimate the isolated effect of correction-aware memory because the semantic floor was zero. The proposed follow-up changes model and harness and therefore must be analyzed as a new experiment.

## 9. Ethics, Security, and Research Status

The architecture is intended to constrain, not expand, model authority. Models propose; external policy and evaluators decide. Candidate execution is bounded, and hidden tests, signing keys, credentials, and private topology are excluded from model-visible and public artifacts. Public bundles are scanned for prohibited fields and secrets, but such scanning reduces rather than eliminates disclosure risk.

Correction and retraction histories can contain sensitive information even when payloads are content-addressed. Deployments should minimize retained raw trajectories, separate public and private roles, establish deletion and legal-retention policies, and avoid publishing stable identifiers that enable reidentification. A cryptographically permanent mistake can be ethically worse than an ephemeral one; append-only history requires access control and, where necessary, encrypted or destroyable private payloads.

This manuscript is not peer reviewed. It reports software architecture, deterministic fixtures, a bounded live campaign, and a negative semantic result. It claims no general agent improvement, model safety, LoRA efficacy, production readiness, novelty determination, or authority beyond the named experimental policy. The later EGV/AVO/Nemotron campaign and the matched memory evaluation remain not evaluated in this study.

## Availability

This manuscript (`manuscript.md`), its typeset PDF (`paper.pdf`), BibTeX citation record (`citation.bib`), and the cohort scope-and-boundary summary ledger (`results/RESULTS.md` and JSON index) are openly archived under the Apache-2.0 License in the USAXSI Public Research repository (https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-08-26_dense-retrieval-and-evidence-substrates) and on the canonical USA Nexus Super Intelligence research portal (https://usaxsi.com/research/papers/evidence-governed-variation/). Internal exploratory runner scripts and historical intermediate working snapshots not required to inspect the reported specifications and summary metrics are omitted from this public archive.

## 11. Conclusion

Correction-aware agent memory is not merely “RAG over failures.” It is a current view derived from immutable observations, explicit dependencies, append-only corrections, and externally authorized decisions. EGV operationalizes that view by separating the proposing model from evaluator authority, binding decisions to exact artifacts and policies, and admitting training data only through verified promotion evidence.

The implementation demonstrates substantial mechanism: canonical and content-addressed records, append-only ledger state, correction/retraction semantics, chained signatures, private evaluator separation, bounded execution, public decision replay, arm-scoped retrieval, and fail-closed dataset admission. The completed campaign also demonstrates why mechanism must not be confused with efficacy. Under the frozen Qwen B/D configuration, 960 attempts yielded zero correct candidates and zero training rows. The proper response is neither to erase that result nor to declare the architecture disproven. It is to preserve the negative evidence and run a genuinely matched experiment.

EGV establishes a utility claim only insofar as correction-aware memory improves held-out exact behavior at matched budgets while stale evidence, forged authority, leakage, replay, and restoration failures remain at zero. Until then, it is an auditable hypothesis about how agents should remember—not proof that remembering this way makes them better.

## References

1. Doyle, J. (1979). A truth maintenance system. *Artificial Intelligence, 12*(3), 231-272. <https://doi.org/10.1016/0004-3702(79)90008-0>
2. de Kleer, J. (1986). An assumption-based TMS. *Artificial Intelligence, 28*(2), 127-162. <https://doi.org/10.1016/0004-3702(86)90080-9>
3. Green, T. J., Karvounarakis, G., & Tannen, V. (2007). Provenance semirings. In *Proceedings of PODS '07* (pp. 31-40). <https://doi.org/10.1145/1265530.1265535>
4. Moreau, L., & Missier, P. (Eds.). (2013). *PROV-DM: The PROV Data Model*. W3C Recommendation. <https://www.w3.org/TR/2013/REC-prov-dm-20130430/>
5. Lewis, P., Perez, E., Piktus, A., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems, 33*. <https://proceedings.neurips.cc/paper/2020/hash/6b493230-Abstract.html>
6. Karpukhin, V., Oguz, B., Min, S., et al. (2020). Dense passage retrieval for open-domain question answering. In *Proceedings of EMNLP 2020* (pp. 6769-6781). <https://doi.org/10.18653/v1/2020.emnlp-main.550>
7. Shinn, N., Cassano, F., Gopinath, A., Narasimhan, K., & Yao, S. (2023). Reflexion: Language agents with verbal reinforcement learning. *Advances in Neural Information Processing Systems, 36*. <https://proceedings.neurips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html>
8. Madaan, A., Tandon, N., Gupta, P., et al. (2023). Self-Refine: Iterative refinement with self-feedback. *Advances in Neural Information Processing Systems, 36*. <https://proceedings.neurips.cc/paper_files/paper/2023/hash/91edff07232fb1b55a505a9e9f6c0ff3-Abstract-Conference.html>
9. Yang, J., Jimenez, C. E., Wettig, A., Lieret, K., Yao, S., Narasimhan, K., & Press, O. (2024). SWE-agent: Agent-computer interfaces enable automated software engineering. *Advances in Neural Information Processing Systems, 37*. <https://arxiv.org/abs/2405.15793>
10. Chen, T., Ye, Z., Xu, B., et al. (2026). AVO: Agentic Variation Operators for autonomous evolutionary search. *arXiv preprint arXiv:2603.24517*. <https://arxiv.org/abs/2603.24517>
11. Necula, G. C. (1997). Proof-carrying code. In *Proceedings of POPL '97* (pp. 106-119). <https://doi.org/10.1145/263699.263712>
12. Torres-Arias, S., Afzali, H., Kuppusamy, T. K., Curtmola, R., & Cappos, J. (2019). in-toto: Providing farm-to-table guarantees for bits and bytes. In *28th USENIX Security Symposium* (pp. 1393-1410). <https://www.usenix.org/conference/usenixsecurity19/presentation/torres-arias>
13. Saltzer, J. H., & Schroeder, M. D. (1975). The protection of information in computer systems. *Proceedings of the IEEE, 63*(9), 1278-1308. <https://doi.org/10.1109/PROC.1975.9939>
14. Josefsson, S., & Liusvaara, I. (2017). Edwards-Curve Digital Signature Algorithm (EdDSA). *RFC 8032*. <https://www.rfc-editor.org/rfc/rfc8032.html>
15. Rundgren, A., Jordan, B., & Erdtman, S. (2020). JSON Canonicalization Scheme (JCS). *RFC 8785*. <https://www.rfc-editor.org/rfc/rfc8785.html>
16. SQLite Project. (2026). Write-Ahead Logging. *SQLite Documentation*. <https://www.sqlite.org/wal.html>
17. Gama, J., Zliobaite, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys, 46*(4), Article 44. <https://doi.org/10.1145/2523813>
