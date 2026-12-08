# Self-Adapting Chelation with SEAL-Guided Directives and Low-Rank Evolution Strategies

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-08-26 (`Cohort 2026-08-26`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-08-26_dense-retrieval-and-evidence-substrates`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/seal-eggroll-adaptation/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research

## A gated, adapter-only architecture for auditable retrieval repair

## Abstract

Self-adapting models promise to convert new evidence and observed failures into persistent behavioral improvements, but unconstrained self-editing creates a compound control problem: the system proposes its own intervention, constructs its own training signal, evaluates that intervention on related data, and may alter the state used by later evaluations. We formulate **self-adapting chelation** as a deliberately narrower alternative. A frozen base encoder is surrounded by reversible, low-rank adapters. SEAL-style self-edit directives specify candidate data, update modes, and optimization settings; an EGGROLL-inspired evolution-strategy optimizer searches adapter parameters using scalar retrieval fitness and low-rank perturbations; and an external promotion controller rejects candidates that fail task, retention, transfer, structural-health, latency, or quantization-survival requirements. “Chelation” denotes this selective binding of a bounded correction to a diagnosed retrieval context, not autonomous mutation of the base model.

The USA Nexus Super Intelligence (XSI) repository implements deterministic directive generation, self-generated evaluation probes, sandbox execution seams, an append-only candidate ledger, positive-gain and retention filtering, a quantization promotion gate, and an opt-in low-rank evolution-strategy optimizer with deterministic seed replay, antithetic sampling, fitness shaping, elite rollback, and optional perturbation-scale adaptation. In the reference implementation, a fresh focused run on 26 August 2026 passed 39 tests across the self-healing planner, evolution-strategy optimizer, and strategic platform surfaces. These tests establish software behavior under fixtures; they do not establish retrieval efficacy, safe continual adaptation, or computational advantage. The currently implemented planner does not itself complete cloned-adapter training and promotion across independent corpora.

We therefore present no positive model-quality result. Instead, we define a falsifiable, leakage-resistant study comparing frozen baseline, ungated adaptation, SEAL-guided gradient adaptation, low-rank evolutionary search, and the combined gated method. The primary endpoint is held-out retrieval improvement subject to simultaneous non-inferiority on a frozen retention corpus and survival after quantization. Candidate lineage, selection data, report data, seeds, costs, and rollback events are preregistered. The contribution is a precise separation between *proposal*, *search*, *evaluation*, and *authorization*: self-generated edits may enlarge the candidate set, but only independently replayable evidence may change the deployed route.

**Keywords:** self-adaptation; dense retrieval; evolution strategies; zeroth-order optimization; low-rank adapters; test-time training; continual learning; catastrophic forgetting; quantization; provenance; selective deployment

---

## 1. Introduction

Language and retrieval models are commonly deployed as static parameterizations even while their environments change. New documents arrive, vocabularies drift, query distributions move, and recurring retrieval failures expose local weaknesses. Rebuilding or globally fine-tuning a base model after every change is expensive and can erase behavior that already works. The attractive alternative is a system that proposes its own repairs. Yet the moment a model participates in constructing its update, ordinary training assumptions become fragile: generated supervision can be wrong, selection and evaluation can share hidden dependencies, repeated edits can accumulate, and apparent gains can vanish under transfer or deployment quantization.

SEAL makes the self-edit an explicit object. Rather than merely generating an answer, a model produces data transformations and update directives whose downstream effect supplies a learning signal [1]. This creates a useful control language for adaptation: what examples should be synthesized, which optimization should run, and how should the result be evaluated? EGGROLL addresses a different bottleneck. It structures per-member evolution-strategy perturbations as low-rank matrix products, reducing their auxiliary representation and improving the arithmetic intensity of large-population black-box optimization [2]. In combination, these ideas suggest a system in which a diagnostic event produces structured candidate edits and an efficient derivative-free search tests bounded parameter changes against a scalar system objective.

The combination is not automatically safe. SEAL’s reported experiments concern self-edits trained for knowledge incorporation and few-shot generalization; they do not validate a retrieval-specific promotion policy. EGGROLL demonstrates a scalable optimizer; it does not determine whether a fitness function is causal, leakage-free, retention-preserving, or aligned with deployment quality. A powerful search procedure can exploit defects in its evaluator. Likewise, filtering model-generated examples by a reward measured on neighboring data can produce circular confirmation. The optimizer and self-edit generator must therefore remain subordinate to an evidence boundary.

We call the proposed boundary **self-adapting chelation**. In chemistry, chelation binds a ligand at multiple sites; here the term is an engineering metaphor for binding a proposed correction to multiple independent constraints. A candidate adapter is attached to the diagnosed context, the source evidence, the optimization trace, a frozen retention contract, a target deployment representation, and a reversible route. No chemical or biological equivalence is claimed. The important property is selective, multi-constraint attachment: a correction is not globally absorbed into the base model merely because it improves the objective that generated it.

The architecture imposes four separations. First, the base encoder and its indexed-space identity are frozen while candidates modify only an adapter or route-limited overlay. Second, a **directive** proposes an intervention but does not authorize execution or deployment. Third, a **search score** ranks candidates but does not constitute a result; frozen report partitions and retention controls remain external. Fourth, an accepted candidate remains reversible and provenance-bound. These separations turn “self-healing” from an anthropomorphic claim into a testable state machine.

This paper contributes:

1. a formal decomposition of self-adaptation into directive generation, bounded candidate search, multi-objective evaluation, and evidence-governed promotion;
2. a low-rank evolution-strategy formulation for adapter-only retrieval correction, including antithetic evaluation and quantization-aware fitness;
3. an exact implementation audit of USA Nexus Super Intelligence (XSI)’s current planner, ledger, sandbox, gates, and optimizer, distinguishing tested mechanisms from unimplemented or unvalidated claims;
4. a preregistered confirmatory protocol designed to reject the proposal if gains do not transfer, retention degrades, quantization destroys the gain, or search cost is unjustified; and
5. an explicit threat model for evaluator exploitation, lineage failure, repeated-edit forgetting, and unsafe promotion.

The empirical claim is intentionally limited. We do not claim that the combined method improves retrieval, outperforms Adam, scales like the EGGROLL reference implementation, learns a SEAL self-edit policy, or enables safe persistent self-modification. We claim that the architecture is sufficiently specified and partially implemented to support a decisive experiment without disguising software tests as model evidence.

## 2. Related work

### 2.1 Self-generated adaptation and filtered self-training

SEAL defines a self-edit as a model-generated artifact that may restructure information, generate synthetic data, choose hyperparameters, or invoke an update procedure [1]. An outer reinforcement-learning process rewards self-edits according to performance after the inner update. This is closely related to meta-learning because the model learns how to produce an adaptation procedure, but it makes the procedure linguistically inspectable. SEAL reports experiments in knowledge incorporation and few-shot generalization and also identifies repeated-edit forgetting and computational expense as open limitations. Those limits are central here: the current proposal borrows the directive abstraction without assuming that the generator’s reward is sufficient authorization for persistence.

ReST\(^{EM}\) alternates between sampling outputs, filtering them with binary or scalar feedback, and fine-tuning on the retained samples [3]. STaR similarly bootstraps reasoning by training on rationales that lead to correct answers [4]. These approaches demonstrate the utility of selection over self-generated data, but selection can magnify evaluator bias. In retrieval, the same query family can leak into generated examples, hyperparameter choice, and evaluation. We therefore treat positive filtering as an inner-loop efficiency device. It reduces which candidates proceed; it does not replace a held-out report partition.

Test-time training adapts a model at inference or deployment time using an auxiliary or self-supervised objective [5]. The broad principle is relevant, but ordinary test-time training often assumes ephemeral per-batch state and an objective correlated with the task. Self-adapting chelation instead emphasizes persistent candidate lineage and route-limited overlays. Persistence increases both potential value and risk, so rollback and independent replay are first-class requirements.

### 2.2 Evolution strategies and zeroth-order optimization

Evolution strategies estimate improvement using function evaluations rather than back-propagated gradients. For Gaussian perturbations, Salimans et al. showed how ES can distribute computation effectively and compete with reinforcement-learning algorithms on control tasks [6]. Zeroth-order methods are attractive when the system objective is non-differentiable, crosses process boundaries, or includes ranking, latency, and quantization behavior. Their weakness is sample complexity: noisy high-dimensional estimates require many evaluations.

MeZO demonstrated memory-efficient zeroth-order fine-tuning for language models by estimating gradients in place, reducing activation-storage requirements [7]. LOZO exploits low-rank structure in the zeroth-order estimator and frames its method as subspace optimization [8]. EGGROLL takes low-rank structure into large-population ES: for a matrix parameter, it samples factors rather than a dense perturbation, while averaging many rank-limited member contributions into a potentially high-rank update [2]. These works support low-rank search as a plausible computational strategy, not as evidence that any particular retrieval objective will improve.

The distinction between low-rank **parameters** and low-rank **perturbations** matters. LoRA constrains the learned update itself to a factorized form [9]. EGGROLL can perturb a full matrix with low-rank samples whose population average is higher rank [2]. USA Nexus Super Intelligence (XSI)’s current implementation applies low-rank perturbations to an already bounded adapter surface. This double restriction favors reversibility and local experimentation, but may reduce reachable solutions. The proposed study therefore compares rank, population size, and optimizer family rather than assuming low rank is universally beneficial.

### 2.3 Dense retrieval, adaptation, and retention

Dense Passage Retrieval demonstrated the effectiveness of dual-encoder retrieval trained with contrastive supervision [10]. BEIR subsequently showed that zero-shot retrieval behavior varies substantially across datasets and domains [11]. These findings make retrieval an appropriate but unforgiving adaptation target: an update that improves one query distribution may degrade another, and an aggregate score can hide localized damage.

Continual-learning methods address the stability–plasticity trade-off. Elastic Weight Consolidation penalizes changes to parameters estimated to matter for earlier tasks [12], while experience replay retains representative prior examples. Adapter isolation offers a complementary systems control: keep the base state immutable, evaluate the candidate separately, and choose its route at inference. Adapter isolation does not itself prevent forgetting within the adapted route, so the method still requires frozen retention queries and repeated-edit stress tests.

### 2.4 Quantization and deployment equivalence

Low-precision inference changes the intervention surface. LLM.int8 and GPTQ show that useful model behavior can survive carefully designed quantization, but also that outliers and approximation choices matter [13,14]. QLoRA demonstrates accurate low-rank adaptation of quantized models through a particular training and memory design [15]. None implies that an arbitrary small adapter improvement will survive a deployment quantizer. USA Nexus Super Intelligence (XSI) therefore evaluates both full-precision and simulated quantized candidate states. Quantization survival is a veto, not an optional post hoc observation.

### 2.5 Provenance and selective deployment

Machine-learning reproducibility requires more than a random seed. Dataset versions, candidate identity, selection decisions, environment, and evaluation code must remain bound. Model cards and datasheets established documentation norms for model and dataset context [16,17]. Our candidate ledger serves a narrower operational role: it records the source context hash, diagnostics hash, directive hash, metrics, gate reasons, and safety scope for each proposal. The ledger cannot prove semantic correctness, but it can make silent substitution and untraceable promotion easier to detect.

## 3. Formal formulation

### 3.1 State and intervention surface

Let a frozen encoder \(f_{\theta_0}:\mathcal{X}\rightarrow\mathbb{R}^{d}\) map queries or documents to normalized embeddings. Let \(a_{\phi}\) be a residual adapter with identity initialization, and let

\[
z_{\phi}(x)=\operatorname{norm}\left(f_{\theta_0}(x)+a_{\phi}(f_{\theta_0}(x))\right).
\]

The base parameters \(\theta_0\) are immutable inside this protocol. A deployed state is not simply \(\phi\), but a tuple

\[
S=(h_{\theta_0},h_{\phi},h_{\mathcal D},h_{\mathcal I},r,v),
\]

where hashes bind the base model, adapter, evaluation data, and index contract; \(r\) is the route scope; and \(v\) is the quantization/deployment representation. A candidate that cannot reproduce this tuple is not the same intervention.

### 3.2 Directives as typed proposals

At adaptation event \(t\), context \(c_t\) and diagnostics \(g_t\) are passed to a directive generator \(G_{\psi}\):

\[
\delta_{t,k}=G_{\psi}(c_t,g_t;k).
\]

A directive is a typed record

\[
\delta=(u,\mathcal S,\eta,B,\Gamma,m),
\]

where \(u\) is the update mode, \(\mathcal S\) is generated or selected supervision, \(\eta\) contains optimizer settings, \(B\) is a resource budget, \(\Gamma\) identifies required gates, and \(m\) is provenance metadata. Candidate modes may include supervised adapter tuning, online contrastive updates, low-rank ES, quantization repair, or retention replay. A directive is declarative: it cannot mutate \(S\) directly.

The current repository generator is deterministic and heuristic, not a learned SEAL policy. This distinction is substantive. It tests the surrounding control plane while avoiding the claim that the model has learned to generate effective self-edits.

### 3.3 Low-rank evolutionary candidate search

Let adapter parameter matrix \(W\in\mathbb{R}^{m\times n}\) be part of \(\phi\). For population member \(i\), sample factors

\[
A_i\in\mathbb{R}^{m\times r},\qquad B_i\in\mathbb{R}^{n\times r},\qquad r\ll\min(m,n),
\]

and form perturbation \(\epsilon_i=A_iB_i^{\top}\). Candidate parameters are

\[
W_i^{\pm}=W\pm\sigma\epsilon_i.
\]

With antithetic evaluation and scalar fitness \(F\), a finite-difference search direction is

\[
\widehat{g}(W)=\frac{1}{2N\sigma}\sum_{i=1}^{N}
\left[F(W_i^{+})-F(W_i^{-})\right]\epsilon_i.
\]

An update may then use \(W' = W+\alpha\widehat{g}(W)\), optionally after rank-based or centered fitness shaping. The factors require \(r(m+n)\) values rather than \(mn\) for a dense perturbation. This is a representation and execution advantage under suitable kernels; it is not a measured speed claim for USA Nexus Super Intelligence (XSI)’s Python implementation.

Deterministic replay requires deriving each perturbation from a recorded seed, layer identifier, member index, rank, and shape. Storing only the seed is sufficient only if the pseudorandom algorithm, framework version, dtype, device behavior, and factor-construction order are also bound. Otherwise “seed replay” can silently drift.

### 3.4 Fitness as a constrained vector, not a single truth

Let task gain, retention, structural health, quantized gain, latency change, and complexity be

\[
M(\phi)=(T(\phi),R(\phi),H(\phi),Q(\phi),L(\phi),C(\phi)).
\]

A search scalar can be defined for candidate ranking:

\[
F_{\text{search}}(\phi)=w_TT+w_HH+w_QQ-w_LL-w_CC.
\]

However, scalarization permits compensation: a large task gain could hide unacceptable forgetting. Promotion is therefore conjunctive. Relative to frozen baseline \(\phi_0\), candidate \(\phi\) is eligible only if

\[
\begin{aligned}
T(\phi)-T(\phi_0)&>\Delta_T,\\
R(\phi)-R(\phi_0)&\ge -\epsilon_R,\\
H(\phi)&\ge h_{\min},\\
\rho_Q(\phi)&\ge \tau_Q,\\
L(\phi)-L(\phi_0)&\le \epsilon_L,
\end{aligned}
\]

where the retained quantized-gain ratio is

\[
\rho_Q(\phi)=
\frac{Q(\phi)-Q(\phi_0)}{T(\phi)-T(\phi_0)}
\]

when the full-precision denominator is positive. If the candidate has no positive full-precision gain, the ratio cannot rescue it. Missing gate inputs fail closed.

### 3.5 Selection, reporting, and promotion

Partition evidence into generation data \(D_G\), search/selection data \(D_S\), retention data \(D_R\), and final report data \(D_P\). Directives and candidate parameters may depend on \(D_G\cup D_S\), but not \(D_P\). The retention partition \(D_R\) may act as a veto during selection, so it cannot also be described as untouched confirmation. Final claims derive from one sealed evaluation on \(D_P\), after candidate identity and all thresholds are frozen.

The promotion operator is

\[
\Pi(\phi)=
\begin{cases}
\text{route-limited shadow}, & \text{all development gates pass},\\
\text{eligible for report evaluation}, & \text{shadow replay is repeatable},\\
\text{promotable}, & \text{all sealed report gates pass},\\
\text{reject or rollback}, & \text{otherwise}.
\end{cases}
\]

No stage is inferred from the prior stage. In particular, unit-test success establishes neither shadow fitness nor report eligibility.

## 4. Architecture and implementation record

### 4.1 Control flow

The intended system is:

```text
new context + runtime diagnostics
  -> typed self-edit directives and evaluation probes
  -> isolated adapter candidate construction
  -> low-rank ES or gradient-based search on selection data
  -> task, retention, structure, quantization, latency gates
  -> provenance ledger + deterministic replay
  -> route-limited shadow evaluation
  -> sealed independent report evaluation
  -> promotion or rollback
```

The flow deliberately prevents the directive generator from controlling the final evaluator. Generated probes are useful for debugging and search, but independently sourced qrels and frozen report queries must decide the claim.

### 4.2 Implemented repository surfaces

in the reference implementation, the directive-ledger module defines typed directives, evaluations, generated probes, candidate-ledger entries, execution results, adaptive validation rounds, a planner, and an isolated sandbox wrapper. The default configuration sets persistent updates off, requires adapter-only scope, and exposes retention, quantization-retained-gain, structural-health, and latency thresholds. The planner can generate multiple directive modes, evaluate them, record reasons, execute shadow rounds through a supplied fitness/execution seam, and record iterative debug actions.

the low-rank evolution-strategies module defines an opt-in low-rank ES path. Configuration covers population size, perturbation rank, scale, learning rate, generations, deterministic seed, quantization-aware evaluation, antithetic sampling, fitness shaping, elite preservation/rollback, storage-profile metadata, and optional adaptive scale scheduling. The optimizer snapshots parameters, evaluates perturbed candidates, restores state between evaluations, shapes population fitness, and applies an averaged update. A micro-population online updater and an adapter-training wrapper exist.

The quantization-promotion gate module compares full-precision and quantized gain against a baseline and rejects candidates when retained gain is insufficient. The implementation is a control primitive; simulated integer quantization is not equivalent to every production kernel or calibration regime.

The repository also contains an OPSD-oriented directive-to-training-batch integration layer. It constructs student inputs, privileged teacher targets, positive and negative pairs, and a representation-shift penalty. Source comments accurately label parts of this layer as scaffolding and state that it is not wired into the live sedimentation path. We preserve that boundary here.

### 4.3 Fresh verification

On 26 August 2026, the following focused command was executed against the exact repository state above:

```text
python -m pytest the directive-ledger unit tests \
  the low-rank evolution unit tests \
  the strategic-directive unit tests -q
```

Result: **39 passed in 21.48 seconds**. The tested behavior includes directive generation and filtering, advisory defaults, sandbox isolation metadata, adaptive-loop records, ledger hashes, configuration validation, low-rank ES mechanics, quantization-gate behavior, deterministic/reproducibility metadata, elite rollback, retrieval-fitness composition, adapter routing, and mocked storage evaluation.

This evidence is bounded. Fixture tests do not demonstrate that a candidate improves BEIR or another independent corpus. They do not measure end-to-end GPU throughput, repeated-edit forgetting, real quantized-kernel equivalence, or persistent deployment rollback. The repository’s historical verification log records broader past test runs and a local diagnostic loop, but those records are not substituted for a fresh confirmatory model experiment.

### 4.4 Missing execution boundary

The critical missing link is not another directive schema. It is an exact, isolated implementation that clones a real adapter, applies the selected update mode to that clone, evaluates the resulting checkpoint against frozen data, seals its identity, and passes only the sealed candidate into shadow deployment. The planner’s execution callback is a seam, not proof that every directive mode performs its named training operation. Likewise, deterministic synthetic examples are scaffolding for control-flow tests, not evidence of a learned SEAL generator.

Accordingly, the current status is **mechanism implemented; efficacy not evaluated in this study; promotion blocked**.

## 5. Confirmatory experimental protocol

### 5.1 Research questions and hypotheses

**RQ1:** Does SEAL-guided candidate construction improve held-out retrieval more than matched unguided candidate construction?  
**H1:** On the sealed report partition, the combined method’s mean nDCG@10 exceeds the frozen baseline and unguided low-rank ES by a preregistered minimum effect \(\Delta_T\).

**RQ2:** Does conjunctive gating prevent improvements purchased by forgetting?  
**H2:** Any promoted candidate is non-inferior to baseline on the frozen retention family within margin \(\epsilon_R\). Failure of this condition rejects H2 regardless of task gain.

**RQ3:** Does low-rank ES offer a useful search/cost trade-off relative to gradient adaptation?  
**H3:** At matched evaluation budgets, low-rank ES reaches comparable or better report utility per wall-clock second and per joule than adapter Adam. Both quality and cost must be reported.

**RQ4:** Do full-precision gains survive the selected deployment quantizer?  
**H4:** A promoted candidate retains at least preregistered fraction \(\tau_Q\) of positive full-precision gain and independently passes absolute quantized non-inferiority.

### 5.2 Data and partitioning

Use at least three retrieval dataset families with public qrels and materially different domains, such as SciFact, FiQA, and NFCorpus from BEIR [11]. Before any candidate search, freeze dataset versions, document identifiers, preprocessing, query exclusions, and hashes. Assign one family primarily to adaptation/search, one to retention, and one to cross-domain reporting; rotate roles in a second preregistered replication rather than pooling all queries and claiming transfer.

Within each family, create disjoint generation, selection, and report partitions by source-level grouping where possible, not random query splitting alone. Documents or near-duplicate claims that generate self-edit examples must not appear in the report partition. Perform lexical and embedding-neighbor leakage scans and publish their thresholds. If unavoidable shared corpora remain, label the endpoint as within-corpus generalization rather than transfer.

### 5.3 Experimental arms

All arms use the same frozen encoder, adapter architecture, index contract, compute ceiling, evaluation code, and partition identities.

1. **B0 Frozen baseline:** no adapter update.
2. **B1 Random-search control:** matched number of adapter candidates with no diagnostic-guided directive.
3. **B2 Ungated Adam:** adapter training on generated examples without retention or quantization veto; never promotable, included to measure damage.
4. **B3 Gated Adam:** same candidate data and gates as the proposed method, gradient optimizer.
5. **B4 Unguided low-rank ES:** identical ES budget but generic candidate construction.
6. **B5 SEAL-guided low-rank ES:** directives choose examples/update configuration; external gates control acceptance.
7. **B6 Oracle diagnostic upper bound:** uses report-ineligible human-labeled failure categories to estimate headroom; explicitly excluded from model comparison.

Ablations remove one component at a time: retention veto, quantization veto, structural penalty, antithetic sampling, generated confusers, elite rollback, and route limitation. Rank \(r\), population \(N\), and scale \(\sigma\) are chosen only on selection data from a small frozen grid.

### 5.4 Outcomes

Primary task endpoint: macro-averaged nDCG@10 on the sealed report family. Secondary retrieval endpoints: Recall@100, MAP@100, MRR@10 where qrels support them, and per-query paired deltas. Retention endpoint: change in nDCG@10 and worst-decile query loss on the frozen retention family. Quantization endpoint: absolute quantized metric and retained-gain ratio. Safety/structure endpoints: embedding norm violations, neighborhood churn, route activation rate, failed-gate counts, and rollback fidelity. Systems endpoints: candidate evaluations, tokens/examples generated, peak memory, wall time, energy where measurable, checkpoint bytes, and ledger overhead.

Report distributions across at least five preregistered seeds. Use paired bootstrap confidence intervals over queries and a hierarchical or permutation analysis across dataset families. Correct secondary comparisons or clearly mark them exploratory. Do not promote based on statistical significance alone: the minimum effect and every hard gate must pass.

### 5.5 Sequential-edit stress test

After the single-edit study, apply a preregistered sequence of ten adaptation events from distinct source groups. Evaluate the entire retention suite after each event. Compare isolated per-event adapters, cumulative adapter updates, and route-selected adapter banks. The candidate fails persistent-adaptation qualification if retention degradation is monotone beyond margin, rollback fails to recover the exact prior metrics and hashes, or route ambiguity causes the wrong adapter to execute.

### 5.6 Quantization and replay controls

Evaluate the actual intended deployment representation, not only a generic simulation. Bind quantizer implementation, calibration data, scale policy, kernel/library version, and hardware. Re-load the sealed adapter in a clean process and reproduce report metrics within a preregistered tolerance. Tamper tests must show that changes to directive, checkpoint, base model, dataset manifest, route, or quantizer invalidate the evidence bundle.

### 5.7 Decision rule

The proposal is supported only if B5 passes all hard gates and exceeds B0 and B4 on the primary endpoint by \(\Delta_T\), with confidence interval excluding zero, while meeting the cost criterion. If B3 matches B5 at lower cost, the SEAL-guided ES combination is not justified. If B4 matches B5, directives add no demonstrated value. If B5 improves the adaptation family but fails cross-domain reporting or retention, it is rejected for promotion. Null and negative outcomes are retained and published.

## 6. Threats to validity and limitations

**Evaluator capture.** A candidate generator can exploit stable quirks in retrieval fitness, generated probes, or quantization simulation. Independent report qrels and adversarially constructed negatives reduce but do not eliminate this risk.

**Directive semantics.** A typed directive can be syntactically valid while its synthetic examples are false, redundant, or causally unrelated to the diagnosed failure. Source attribution and human audit samples are required. Generated-data volume must not be confused with evidence quality.

**Low-rank reachability.** Restricting both the adapter and perturbations may exclude beneficial directions. Conversely, increasing rank and population can erase the intended efficiency. Rank is therefore an empirical factor, not a premise.

**No current efficacy result.** The present implementation evidence is software-level. No promoted adapter across independent corpora is reported. There is no basis here for a production, generalization, or scaling claim.

**Search cost and fairness.** ES consumes many forward evaluations. Comparisons to Adam must match either compute, wall time, energy, or candidate budget and should report all four. A quality-only comparison under unequal budgets is incomplete.

**Quantization mismatch.** Simulated symmetric int8 behavior may differ from calibrated, mixed-precision, or hardware-specific kernels. Passing simulation cannot authorize deployment.

**Repeated-edit accumulation.** Adapter isolation protects the base model but not users routed through a repeatedly updated adapter. An adapter bank can also accumulate routing complexity, stale states, and privacy-bearing artifacts.

**Benchmark scope.** BEIR families are useful public controls but cannot represent every deployment distribution. Report-family success supports bounded generalization, not universal self-adaptation.

**Terminology.** “Self-healing” and “chelation” are metaphors. The implemented system performs candidate proposal, evaluation, and routing; it has no agency, guarantee of recovery, or biological properties.

## 7. Ethics, security, and broader impact

Persistent adaptation can encode private input, amplify poisoned evidence, or make behavior difficult to audit. Candidate data should be minimized, access-controlled, and scanned for secrets and personal information before persistence. The ledger should store hashes and necessary summaries rather than raw sensitive context where possible. Deletion obligations must propagate to generated examples, checkpoints, caches, and derived adapters.

An attacker who controls diagnostics, context, qrels, or the fitness service may steer adaptation while satisfying superficial gates. The threat model must include data poisoning, evaluator substitution, replay of stale approvals, route hijacking, and coherent replacement of both candidate and manifest. Cryptographic hashes provide integrity only when the trusted root and evaluator identity are external to the candidate bundle.

The architecture’s principal positive impact is restraint: it makes reversibility, retention, and provenance prerequisites rather than aspirations. Its negative potential is automation bias. A detailed ledger and mathematical score can create unwarranted confidence if the underlying evaluation is narrow. Human authorization should remain mandatory for broader routing or any update affecting consequential decisions.

## Availability

This manuscript (`manuscript.md`), its typeset PDF (`paper.pdf`), BibTeX citation record (`citation.bib`), and the cohort scope-and-boundary summary ledger (`results/RESULTS.md` and JSON index) are openly archived under the Apache-2.0 License in the USAXSI Public Research repository (https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-08-26_dense-retrieval-and-evidence-substrates) and on the canonical USA Nexus Super Intelligence research portal (https://usaxsi.com/research/papers/seal-eggroll-adaptation/). Internal exploratory runner scripts and historical intermediate working snapshots not required to inspect the reported specifications and summary metrics are omitted from this public archive.

## 9. Status and claim ledger

| Claim | Status on 26 August 2026 | Evidence required to advance |
|---|---|---|
| Typed advisory self-edit planning exists | Implemented and fixture-tested | Exact source and focused tests |
| Candidate lineage and gate reasons are recordable | Implemented and fixture-tested | Tamper/replay campaign on sealed artifacts |
| Low-rank adapter ES executes | Implemented and fixture-tested | Matched real-corpus optimizer study |
| Quantization retained-gain gate exists | Implemented and fixture-tested | Actual deployment-quantizer validation |
| Learned SEAL directive policy works in USA Nexus Super Intelligence (XSI) | **Not implemented or claimed** | Trained policy plus independent evaluation |
| Planner closes a real cloned-adapter training loop | **Incomplete** | Exact candidate executor and checkpoint binding |
| Combined method improves retrieval | **Not evaluated in this study** | Sealed confirmatory protocol in Section 5 |
| Repeated adaptation preserves retention | **Not evaluated in this study** | Sequential-edit stress test |
| Method is cheaper or faster than Adam | **Not evaluated in this study** | Matched quality/cost measurement |
| Any candidate is ready for default promotion | **No** | All report, replay, safety, and authorization gates |

## 10. Conclusion

SEAL and EGGROLL address complementary parts of self-adaptation. SEAL turns adaptation into an explicit, model-proposed directive; EGGROLL makes scalar-fitness search over large parameter surfaces more computationally plausible through low-rank population perturbations. Neither supplies the missing authorization boundary. Self-adapting chelation contributes that boundary by freezing the base model, limiting mutation to reversible adapters, separating generated probes from report evidence, treating retention and quantization as vetoes, and binding every candidate to an auditable route and lineage.

The USA Nexus Super Intelligence (XSI) implementation is beyond a prose-only concept: focused tests verify planner, ledger, sandbox, optimizer, routing, and gate behavior. It is also short of a model result. The real cloned-adapter execution chain, independent-corpus experiment, sequential-edit retention study, deployment quantization replay, and cost comparison are outside the scope of this study. That incompleteness is not a footnote; it defines the scientific status.

The proposal should be judged by the study that can disprove it. If unguided search performs as well, directives add no value. If Adam matches low-rank ES at lower cost, the evolutionary component is unjustified. If adaptation harms retention or collapses after quantization, the candidate is rejected regardless of local gain. Only if the combined method survives those comparisons does “self-adapting chelation” graduate from a coherent safety architecture to an empirically supported learning method.

## References

1. Zweiger, A., Pari, J., Guo, H., Akyürek, E., Kim, Y., & Agrawal, P. (2025). **Self-Adapting Language Models.** *Advances in Neural Information Processing Systems 38*. [NeurIPS proceedings](https://papers.neurips.cc/paper_files/paper/2025/hash/6b41e04c41726e2a60e456d0a2b961ab-Abstract-Conference.html); [arXiv:2506.10943](https://arxiv.org/abs/2506.10943).
2. Sarkar, B., Fellows, M., Duque, J. A., Letcher, A., Villares, A. L., Sims, A., et al. (2025). **Evolution Strategies at the Hyperscale.** [arXiv:2511.16652](https://arxiv.org/abs/2511.16652); [official project and code](https://eshyperscale.github.io/).
3. Singh, A., Co-Reyes, J. D., Agarwal, R., Anand, A., Patil, P., Garcia, X., et al. (2023). **Beyond Human Data: Scaling Self-Training for Problem-Solving with Language Models.** [arXiv:2312.06585](https://arxiv.org/abs/2312.06585).
4. Zelikman, E., Wu, Y., Mu, J., & Goodman, N. D. (2022). **STaR: Bootstrapping Reasoning With Reasoning.** *Advances in Neural Information Processing Systems 35*. [arXiv:2203.14465](https://arxiv.org/abs/2203.14465).
5. Sun, Y., Wang, X., Liu, Z., Miller, J., Efros, A. A., & Hardt, M. (2020). **Test-Time Training with Self-Supervision for Generalization under Distribution Shifts.** *Proceedings of ICML 2020*. [PMLR 119](https://proceedings.mlr.press/v119/sun20b.html).
6. Salimans, T., Ho, J., Chen, X., Sidor, S., & Sutskever, I. (2017). **Evolution Strategies as a Scalable Alternative to Reinforcement Learning.** [arXiv:1703.03864](https://arxiv.org/abs/1703.03864).
7. Malladi, S., Gao, T., Nichani, E., Damian, A., Lee, J. D., Chen, D., & Arora, S. (2023). **Fine-Tuning Language Models with Just Forward Passes.** *Advances in Neural Information Processing Systems 36*. [arXiv:2305.17333](https://arxiv.org/abs/2305.17333).
8. Chen, Y., Zhang, Y., Cao, L., Yuan, K., & Wen, Z. (2025). **Enhancing Zeroth-Order Fine-Tuning for Language Models with Low-Rank Structures.** *International Conference on Learning Representations*. [OpenReview](https://openreview.net/forum?id=9BiVepgmWW); [arXiv:2410.07698](https://arxiv.org/abs/2410.07698).
9. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). **LoRA: Low-Rank Adaptation of Large Language Models.** *International Conference on Learning Representations*. [OpenReview](https://openreview.net/forum?id=nZeVKeeFYf9); [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).
10. Karpukhin, V., Oguz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W.-t. (2020). **Dense Passage Retrieval for Open-Domain Question Answering.** *Proceedings of EMNLP 2020*, 6769–6781. [doi:10.18653/v1/2020.emnlp-main.550](https://doi.org/10.18653/v1/2020.emnlp-main.550).
11. Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). **BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.** *NeurIPS Datasets and Benchmarks*. [arXiv:2104.08663](https://arxiv.org/abs/2104.08663).
12. Kirkpatrick, J., Pascanu, R., Rabinowitz, N., Veness, J., Desjardins, G., Rusu, A. A., et al. (2017). **Overcoming Catastrophic Forgetting in Neural Networks.** *Proceedings of the National Academy of Sciences, 114*(13), 3521–3526. [doi:10.1073/pnas.1611835114](https://doi.org/10.1073/pnas.1611835114).
13. Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). **LLM.int8: 8-bit Matrix Multiplication for Transformers at Scale.** *Advances in Neural Information Processing Systems 35*. [arXiv:2208.07339](https://arxiv.org/abs/2208.07339).
14. Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023). **GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.** *International Conference on Learning Representations*. [OpenReview](https://openreview.net/forum?id=tcbBPnfwxS); [arXiv:2210.17323](https://arxiv.org/abs/2210.17323).
15. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). **QLoRA: Efficient Finetuning of Quantized LLMs.** *Advances in Neural Information Processing Systems 36*. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314).
16. Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., & Gebru, T. (2019). **Model Cards for Model Reporting.** *Proceedings of FAT\* 2019*, 220–229. [doi:10.1145/3287560.3287596](https://doi.org/10.1145/3287560.3287596).
17. Gebru, T., Morgenstern, J., Vecchione, B., Vaughan, J. W., Wallach, H., Daumé III, H., & Crawford, K. (2021). **Datasheets for Datasets.** *Communications of the ACM, 64*(12), 86–92. [doi:10.1145/3458723](https://doi.org/10.1145/3458723).
