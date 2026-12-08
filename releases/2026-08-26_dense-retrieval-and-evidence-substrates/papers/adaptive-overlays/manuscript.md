# Adaptive Overlays for Evidence-Governed Test-Time Computation

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-08-26 (`Cohort 2026-08-26`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-08-26_dense-retrieval-and-evidence-substrates`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/adaptive-overlays/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research

**Manuscript type:** Methods and systems paper  
**Document status:** Scholarly preprint; not peer reviewed  
**Evidence status:** The artifact schemas, fail-closed decision logic, campaign integration, and software tests described here are directly inspectable. No independent campaign currently establishes a model-quality or quality-per-cost gain from adaptive overlays.

## Abstract

Test-time computation can improve a model's answer by sampling additional candidates, searching over partial solutions, invoking tools, or applying verification. Uniformly spending that computation is inefficient, while silently adapting a deployed system introduces a different hazard: a query-specific improvement can be mistaken for a durable policy improvement. We introduce the **adaptive overlay**, an evidence-governed systems abstraction for allocating bounded computation to difficult inputs without mutating the protected base system. An overlay is an ephemeral, content-addressed record that binds an input identity to candidate routes, measured deltas, safety and negative evidence, budget consumption, trajectory diagnostics, verifier judgments, holdout status, limitations, and a rollback target. It is a candidate policy, not a self-authorizing controller.

We formalize overlay selection as constrained selective computation. For each input, a policy chooses a branch set and budget to maximize expected utility relative to a frozen baseline, subject to average cost, tail-latency, regression-risk, coverage, and evidence constraints. The distinction between an oracle branch-set gain and the realized gain of a selector makes routing error measurable. A replay/holdout validation rule fails closed when either split is missing, readiness is absent, hard-negative behavior regresses, or the overlay's selected route falls below declared safety thresholds. Trajectory diagnostics separately expose looping, memory burden, blocker recurrence, and cost per safe improvement.

The USA Nexus Super Intelligence (XSI) implementation currently provides observation-only channel normalization, deterministic artifact hashes, branch-set summaries, readiness and hard-negative reports, advisory collection budgets, verifier evidence cards, campaign sidecars, and promotion-linkage checks. Thirteen focused unit tests pass in the reference implementation; this verifies software contracts rather than scientific efficacy. No accepted experiment yet demonstrates that the proposed selector improves retrieval, reasoning, calibration, or quality per unit cost on untouched data. We therefore present a falsifiable evaluation protocol rather than a promoted method. The principal contribution is a governance boundary for test-time scaling: extra computation may explore locally, but persistence requires independent evidence, matched-budget comparison, exact provenance, and reversible review.

**Keywords:** test-time compute; inference-time scaling; adaptive routing; selective prediction; verification; provenance; rollback; retrieval; evidence governance; reproducibility

## 1. Introduction

Inference is no longer necessarily a single forward pass. A contemporary language or retrieval system may generate multiple candidates, reformulate a query, rerank evidence, search a tree of partial solutions, call a tool, consult a verifier, or repeat a reasoning step. Self-consistency demonstrated that sampling several reasoning paths and aggregating their answers could outperform greedy decoding on multiple reasoning benchmarks [1]. Tree of Thoughts made the search structure explicit by evaluating and expanding intermediate states [2]. More recent work studies how the value of this extra computation depends on problem difficulty and how a fixed budget should be distributed across inputs [3–6].

This creates two distinct design problems. The **allocation problem** asks which input should receive which computation. The **governance problem** asks what the system is allowed to infer from a successful local computation. A large branch set can contain a strong answer even when no deployable selector can identify it. A verifier can reject a bad candidate without proving that an accepted candidate is correct. A route that helps on replay can encode leakage, overfit an evaluator, or fail under a held-out distribution. A controller that updates itself after every apparent success can turn transient, query-specific evidence into durable state before the evidence has earned that role.

We propose adaptive overlays as a systems-level separation between exploration and persistence. The protected base system remains frozen. For a difficult input, an overlay may describe a bounded set of temporary variations: a different model, retrieval intervention, query reformulation, mask, adapter, guardrail, or other declared route. Each variation produces an observation record. The overlay report summarizes what was tried, the measured change relative to a baseline, whether any branch improved, whether the selected branch matched the oracle branch, what the computation cost, and which safety or promotion blockers occurred. A compact artifact card links the candidate to replay, holdout, hard-negative, verifier, safety, and rollback evidence. The overlay can be discarded without changing durable behavior.

The phrase *adaptive overlay* is intentionally narrower than online learning. The current implementation does not update base-model weights, autonomously route production traffic, or promote a policy. It translates existing experimental rows into a common evidence vocabulary and packages downstream validation records. Its budget rule is advisory. Its readiness rule authorizes broader validation, not deployment. Its verifier card records an evaluator's claim, not ground truth. This distinction is essential because infrastructure that can represent a decision is not evidence that the decision is beneficial.

The paper makes five contributions:

1. It defines an overlay as a content-addressed, reversible evidence object for query-local test-time computation.
2. It formulates compute allocation as constrained selective computation and separates branch-set oracle value from selector value.
3. It specifies fail-closed replay, holdout, hard-negative, trajectory, and verifier contracts.
4. It reports the exact maturity of the USA Nexus Super Intelligence (XSI) software surface without converting unit-test success into model efficacy.
5. It gives a preregisterable evaluation capable of falsifying both the utility and the safety claims.

The central thesis is conservative: test-time computation should be easy to try and hard to persist. An input may justify temporary additional work; only independent, versioned, matched-budget evidence can justify making that work part of the durable system.

## 2. Related Work

### 2.1 Sampling, search, and inference-time scaling

Self-consistency samples diverse chains of thought and marginalizes over their answers [1]. It established a useful baseline for branch-set computation: diversity can reveal solutions absent from greedy decoding. Tree of Thoughts generalizes this idea to deliberate search over intermediate text states, using a language model to propose and evaluate continuations [2]. These methods show that the candidate set matters, but they do not by themselves solve allocation. Fixed best-of-​\(N\) and fixed tree widths spend the same nominal effort on easy and hard instances.

Snell et al. compare verifier-guided search and adaptive modification of a model's response distribution, finding that the effective test-time strategy depends on prompt difficulty [3]. Their compute-optimal framing motivates per-input allocation instead of uniform scaling. BEST-Route jointly chooses a model and a sample count, using query difficulty and quality thresholds to negotiate cost and quality [4]. Zhai et al. cast adaptive allocation as expected-accuracy maximization under an average compute constraint, solve a Lagrangian oracle, and learn a lightweight allocator from the oracle actions [5]. ODAR routes between fast and slow agents using a difficulty estimator and risk-sensitive fusion [6]. These works provide direct evidence that allocation policies can improve a compute–quality frontier in their evaluated settings. They do not establish that USA Nexus Super Intelligence (XSI)'s overlay selector does so; the models, tasks, costs, and verification signals must be re-evaluated.

Our abstraction differs in emphasis. It does not prescribe a particular generator, search algorithm, or difficulty estimator. Instead, it makes the allocation decision reviewable and binds it to evidence that can later be rejected. An overlay may wrap best-of-​\(N\), a route across models, a retrieval intervention, or a verifier-guided branch search. The common requirement is that baseline, alternatives, selection, cost, and validation remain distinguishable.

### 2.2 Verification and process evidence

Extra candidates are useful only if a system can choose among them. Outcome supervision scores completed solutions, whereas process supervision evaluates intermediate steps. Uesato et al. show that process-based supervision can improve the detection of reasoning errors and discuss the role of human feedback in mathematical reasoning [7]. Lightman et al. train process reward models from step-level judgments and report that process supervision can outperform outcome supervision for difficult mathematical problems [8]. These results support the use of fine-grained evidence, while also warning that a verifier is a learned component with a particular training distribution.

DeepVerifier scales rubric-guided verification at inference time and feeds structured failure feedback into iterative refinement [9]. The adjacent idea for overlays is a **verifier evidence card**: record the rubric, subject, pass/fail judgment, score, reasons, blockers, and source. USA Nexus Super Intelligence (XSI) deliberately stops before turning that card into an autonomous refinement loop. A verifier can be correlated with correctness, biased toward stylistic features, vulnerable to shared-model errors, or overfit by repeated optimization. Accordingly, verifier acceptance is one input to review, never a substitute for held-out outcome evidence.

Self-Refine [10] and Reflexion [11] demonstrate ways in which language models or agents can use feedback from their own outputs and environment to improve subsequent attempts. ReAct interleaves reasoning with actions and observations [12]. These systems motivate trajectory-level logging: when behavior unfolds over multiple attempts, endpoint quality alone can conceal loops, accumulating context, repeated blockers, and high-cost failures. TIDE explicitly evaluates test-time improvement through temporal dynamics, looping, and working-memory burden [13]. The overlay trajectory report adopts that diagnostic orientation without claiming to reproduce TIDE's evaluator.

### 2.3 Selective prediction, abstention, and risk control

Selective prediction studies systems that answer on a chosen subset of inputs and abstain elsewhere. The risk–coverage perspective makes two failure modes visible: a selective system may be inaccurate where it acts, or trivially safe because it almost never acts. SelectiveNet jointly optimizes prediction and selection under a target coverage [14]. Adaptive overlays use the protected baseline as a semantic form of abstention: if the overlay is not justified, the system keeps the baseline route rather than returning no result.

This substitution changes the loss. An overlay should be judged on its **incremental** utility and harm relative to the base system. False-positive activation can make a correct baseline answer worse; false-negative activation forgoes a possible improvement but preserves baseline behavior. Safety-sensitive applications may therefore assign asymmetric costs to these errors. Conformal risk control provides tools for selecting procedures whose risk is bounded with high probability under exchangeability assumptions [15]. Such methods are promising for calibrating an activation threshold, but their guarantees would apply only under the stated data assumptions and loss definition. They do not make distribution shift disappear.

### 2.4 Routing, adaptation, and provenance

Model routing ordinarily selects among fixed endpoints. Overlay routing may also select temporary transformations, evidence pools, adapters, or retrieval actions. The additional flexibility raises provenance requirements. If an intervention changes candidates, context, or ranking, its identity must include the input, task, seed, profile, route, source artifact, and configuration. Otherwise an apparent improvement cannot be reproduced or rolled back.

The USA Nexus Super Intelligence (XSI) design therefore resembles an event-sourced review object more than a mutable policy table. Deterministic hashes identify normalized records. Replay and holdout reports are linked by hash. A promotion decision points to the artifact card and rollback target. This does not provide cryptographic authenticity, distributed atomicity, or authorization by itself. It does provide a stable unit that stronger signing, storage, and approval controls could govern.

## 3. Formal Framework

### 3.1 Base system, overlays, and branch sets

Let \(x\sim\mathcal{D}\) denote an input and let \(a_0\) be the protected baseline action. A finite action set \(\mathcal{A}(x)=\{a_0,a_1,\ldots,a_K\}\) contains allowed temporary routes. An action may identify a model, prompt, retrieval profile, adapter, verifier sequence, or composite graph. Executing action \(a\) yields output \(y_a\), cost vector \(c(x,a)\), and observable evidence \(e(x,a)\). Cost may include tokens, calls, latency, energy proxy, memory, and monetary charge rather than a single scalar.

Let \(m(y_a,x)\) be a task-specific quality measure evaluated only where its provenance is valid. Define incremental utility relative to the baseline as

\[
\Delta(x,a)=m(y_a,x)-m(y_{a_0},x).
\]

For a branch set \(B(x)\subseteq\mathcal{A}(x)\), the hindsight oracle improvement is

\[
\Delta^*(x,B)=\max_{a\in B(x)}\Delta(x,a).
\]

A deployable selector \(\pi\) observes only admissible features \(z(x,B)\) and chooses \(\hat a=\pi(z)\). Its realized improvement is \(\Delta(x,\hat a)\). The selection or oracle gap is

\[
g_{\mathrm{oracle}}(x)=\max\{0,\Delta^*(x,B)-\Delta(x,\hat a)\}.
\]

This gap prevents pass@\(K\) from being mistaken for deployable performance. A branch set may contain a good route while the selector consistently chooses another. Conversely, reporting only the selected route hides whether useful alternatives were available.

### 3.2 Safe improvement and regression

Let \(\epsilon>0\) be a preregistered minimum meaningful improvement and let \(b(x,a)\in\{0,1\}\) mark a blocker such as a safety failure, active negative, invalid provenance, or policy violation. A branch is a **safe pass** when

\[
\Delta(x,a)>\epsilon \quad\land\quad b(x,a)=0.
\]

A branch set regresses if any enabled candidate falls below a negative tolerance,

\[
r(x,B)=\mathbb{1}\left[\min_{a\in B(x)}\Delta(x,a)< -\epsilon_{-}\right].
\]

The implemented summary reports pass@\(K\), safe-pass@\(K\), regressed@\(K\), mean best delta, mean branch delta, and mean oracle gap over groups keyed by task, seed, and input identity. These are descriptive statistics. Their validity depends on the upstream metric, grouping, complete labels, and independence of the evaluation split.

### 3.3 Constrained selective computation

Let a budget policy \(\beta(x)\) choose branch width, search depth, or another compute level \(j\in\{0,\ldots,J\}\). A general objective is

\[
\max_{\beta,\pi}\; \mathbb{E}_{x\sim\mathcal{D}}[\Delta(x,\pi;\beta)]
\]

subject to

\[
\mathbb{E}[C(x;\beta)]\le \bar C,\qquad
Q_{p}(L(x;\beta))\le \bar L_p,
\]

\[
\Pr(\Delta(x,\pi;\beta)<-\epsilon_{-})\le \rho,\qquad
\operatorname{Cov}(\beta>0)\in[c_{\min},c_{\max}],
\]

where \(C\) is aggregate compute, \(L\) is latency, \(Q_p\) is a tail quantile, \(\rho\) is a tolerated regression probability, and coverage is the fraction of inputs receiving extra computation. A Lagrangian relaxation can price average cost,

\[
\mathcal{L}(\beta,\pi,\lambda)=
\mathbb{E}[\Delta(x,\pi;\beta)-\lambda C(x;\beta)]+\lambda\bar C,
\]

but tail and safety constraints should remain explicit rather than being hidden inside a single utility coefficient.

The current USA Nexus Super Intelligence (XSI) budget function is not a learned solution to this optimization. It maps readiness blockers, trajectory warnings, uncertainty, coverage novelty, and blocker history into `observe_only`, `standard_collection`, or `broaden_collection`, bounded by declared minimum and maximum budget units. It is marked `advisory_only`. This is a useful control-plane contract, not evidence of optimal allocation.

### 3.4 Evidence states and promotion

For candidate \(h\), define an evidence tuple

\[
E_h=(R_h,H_h,N_h,V_h,S_h,T_h,P_h),
\]

where \(R\) is replay evidence, \(H\) holdout evidence, \(N\) hard-negative evidence, \(V\) verifier evidence, \(S\) safety evidence, \(T\) trajectory diagnostics, and \(P\) provenance plus rollback. Readiness for broader validation is distinct from promotion:

\[
\mathrm{Ready}(h)=1 \nRightarrow \mathrm{Promote}(h)=1.
\]

The implementation fails readiness when there are too few evaluated groups, safe-pass rate is too low, regression rate exceeds its threshold, mean best delta is too small, promotion blockers exist, active negatives exist, or hard-negative replay has blockers. Validation then requires both replay and holdout readiness and checks holdout safe-pass and regression thresholds. Missing holdout evidence is an explicit blocker. Even a validation-ready record is only *eligible for promotion review*; it does not execute promotion.

### 3.5 Trajectory health

For a multi-step overlay trajectory \(\tau=(s_0,a_1,s_1,\ldots,a_T,s_T)\), endpoint utility does not capture operational health. We track at least:

\[
T,\quad C(\tau),\quad M(\tau),\quad
\frac{C(\tau)}{\max(1,N_{\mathrm{safe}})},\quad
N_{\mathrm{repeat}},\quad
N_{\mathrm{blocker}}(a).
\]

These denote length, compute, report or memory burden, budget per safe pass, repeated-branch count, and blocker recurrence by channel. An oracle-gap trend can reveal whether further search is closing the gap or merely consuming resources. These signals are diagnostic rather than causal: a loop count may correlate with hard problems, and cost per safe pass is undefined when no safe pass exists. Their purpose is to make such failure visible before persistence.

## 4. System and Protocol Record

### 4.1 Observation-only normalization

The inspected USA Nexus Super Intelligence (XSI) module begins with an explicit contract: it does not route or promote. It normalizes existing Engine-Scope rows into channel-variation records. Channel types are inferred from declared profile, action, intervention, and row type, with categories including baseline, adapter, query reformulation, mask gate, chelation, guardrail, and generic engine profile. Each record contains task, seed, input identity, channel identity and type, aggression and protection levels, metric delta, active-negative and safety flags, promotion blocker, advisory decision, reason, source metadata, and the original normalized source row.

Record identity is content-derived. JSON-safe data are serialized with sorted keys and compact separators, hashed with SHA-256, and represented by a truncated hexadecimal identifier. This supports stable comparison and linkage; it is not a collision-proof archival signature because the public identifier retains only part of the digest and no signing authority is included.

Baseline rows and reference rows are marked frozen. Active-negative rows map to damping candidates, positive rows to amplification candidates, and blockers to protective decisions. These mappings create a common vocabulary across existing diagnostics. They do not execute the mapped action.

### 4.2 Branch summaries and readiness

Records with numeric deltas are grouped by task, seed, and input. The summary identifies the best non-baseline candidate, whether its delta exceeds a declared threshold, whether it is clear of blockers and active-negative flags, whether any candidate regressed, and—when a row carries a selected-action decision—the difference between the selected and best delta. Aggregation produces the branch-set statistics defined in Section 3.

Readiness defaults are deliberately strict but not scientifically universal: a minimum evaluated-group count, minimum safe-pass rate, maximum regression rate, minimum mean-best delta, and zero explicit blockers. These are software defaults, not calibrated operating points. A research campaign must preregister thresholds based on the task loss and risk tolerance. Importantly, the readiness result's next action is either broader replay/holdout validation or continued observation. It never says to deploy.

Hard-negative rows receive a separate summary. A record blocks when it carries a promotion blocker, an active-negative flag, or a negative metric delta. Keeping this evidence separate discourages averaging rare but important failures into a positive mean.

### 4.4 Campaign integration and tested contract

The Model-Scope campaign path can load replay and holdout overlay reports; emit report, holdout, validation, collection-policy, and artifact-card JSON sidecars; include overlay summaries in integrated diagnostics; and pass readiness into a comparator-first promotion contract. The promotion contract can require a supported schema, the expected report type, readiness, absence of blockers, an artifact-card reference, and rollback linkage.

In the reference implementation, the adaptive-overlay unit contract suite passed all 13 contract tests covering normalization, frozen baselines, stable intake records, branch-set metrics, blocker and hard-negative failure, clean synthetic readiness, compact artifact linkage, missing-holdout failure, trajectory burden, advisory budgeting, and review-only verifier cards. Unit-test success establishes that these declared examples satisfy the code contracts. It does not establish external validity, calibration, model improvement, production safety, or throughput.

## 5. Evidence-Bounded Findings

The accepted findings are structural.

First, the implementation can represent temporary variations without mutating the base system. The record vocabulary distinguishes baseline, candidate, protection level, blocker, and advisory decision. Stable identifiers support replay linkage.

Second, the implementation distinguishes candidate-set opportunity from selector performance. It reports both best available delta and selected delta when selection evidence exists, yielding an oracle-gap diagnostic. This prevents an oracle best-of-​\(K\) result from being silently reported as routable gain.

Third, validation is programmed to fail closed on absent holdout evidence and on explicit negative signals. Hard-negative regression, promotion blockers, active negatives, and inherited replay or holdout blockers remain visible. An artifact card can carry a rollback reference and evaluator evidence without turning either into authority.

Fourth, the implementation accounts for more than endpoint score. Budget units, repeat behavior, report burden, blocker recurrence, and cost per safe pass can be summarized. The budget recommendation is visibly advisory.

No accepted scientific result follows beyond these contracts. The repository research record explicitly states that no independent campaign demonstrates a net quality-per-cost gain. The passing examples use constructed rows selected to exercise logic. They do not show that uncertainty predicts overlay benefit, that broadened search is better than a matched baseline, that a verifier selects correct outputs, that trajectory warnings anticipate harm, or that any candidate transfers to unseen tasks. No default self-refinement controller is justified.

This distinction also constrains terminology. We do not call the mechanism *self-improving*. We call it an evidence surface for candidate computation. Future experiments may show positive, null, or harmful effects. All three outcomes are informative if the protocol is frozen and negative results are retained.

## 6. Falsifiable Evaluation Protocol

### 6.1 Hypotheses

The primary utility hypothesis is:

**H1:** Under a matched average compute budget, a learned or preregistered adaptive overlay policy improves mean task utility over the strongest fixed-budget baseline on an untouched test set.

The primary safety hypothesis is:

**H2:** The overlay policy's regression rate and lower-tail incremental utility satisfy preregistered bounds at nontrivial intervention coverage.

Mechanistic hypotheses are:

**H3:** Cheap pre-execution features predict the compute-optimal action better than a frequency-matched random allocator on held-out inputs.

**H4:** Trajectory diagnostics measured before persistence predict harmful overlays beyond input difficulty and compute consumed.

**H5:** Independent verifier evidence reduces selector oracle gap without increasing held-out regression.

Any hypothesis fails if its confidence interval includes the preregistered null or if a required safety gate fails. H1 is not rescued by oracle pass@\(K\) when the selector cannot realize the gain. H2 is not rescued by zero coverage.

### 6.2 Data splits and leakage controls

Use disjoint development, replay, calibration, holdout, and final test partitions. Split by stable semantic groups—not merely random rows—when near-duplicates, repeated questions, shared documents, users, or temporal sequences exist. Freeze the final test labels before policy fitting. Any feature produced using answer correctness, relevance judgments, or verifier feedback unavailable at decision time is oracle-only and must not enter the deployable selector.

At least one evaluation domain should differ from the selector's training domains. Hard negatives should be specified before reading final outcomes and include known active-negative families, misleading confidence, ambiguous prompts, retrieval distractors, and budget-exhaustion cases. Repeated evaluation on holdout converts it into development data; version each exposure and replace the split when decisions depend on it.

### 6.3 Comparator matrix

Compare:

1. the frozen single-pass baseline;
2. uniform fixed-budget best-of-​\(K\) or fixed branch width;
3. random allocation matched on the empirical budget distribution;
4. a simple preregistered difficulty or uncertainty heuristic;
5. the adaptive overlay selector;
6. an oracle allocator that may inspect labels, reported only as an upper bound;
7. overlay ablations without verifier evidence, trajectory features, or hard-negative gating;
8. an always-abstain policy that preserves the baseline.

All non-oracle systems must use identical models, tools, prompts, candidate generators, maximum context, stopping rules, caching policy, and admissible evidence. Compare both equal average compute and equal tail-latency regimes. If providers or hardware introduce stochastic latency, repeat in randomized block order and report the full distribution.

### 6.4 Outcomes

Report task-native quality with exact metric lineage; incremental utility per input; activation coverage; regression probability; lower quantiles of delta; pass@\(K\); safe-pass@\(K\); selected-route gain; oracle gap; tokens, calls, wall time, peak memory, and monetary cost; cost per safe improvement; loop count; and blocker recurrence. For retrieval, bind corpus, qrels, query inclusion, cutoff, gain, ideal-ranking construction, tie policy, candidate-generation depth, and evaluator code. For generated answers, preregister outcome grading and inter-rater or verifier reliability.

Use paired bootstrap or randomization intervals over the correct independence unit. Correct for multiple primary comparisons or designate one primary contrast. Report effect sizes and intervals, not only significance. Safety should use one-sided bounds appropriate to the tolerated regression rate. A mean gain cannot override a failed tail-risk gate.

### 6.5 Promotion rule

A candidate may enter human promotion review only if all of the following hold:

- H1 passes on final untouched data under the matched-budget primary comparison;
- the lower confidence bound on mean incremental utility exceeds the minimum meaningful effect;
- the upper confidence bound on regression rate is below the preregistered tolerance;
- intervention coverage exceeds its minimum usefulness threshold;
- no hard-negative, evaluator, safety, provenance, or rollback blocker is open;
- replay and holdout artifacts reproduce from immutable inputs and exact code;
- a rollback drill succeeds in a non-production environment;
- the artifact card identifies all models, routes, prompts, tools, datasets, metrics, and costs.

Failure means `not promoted`, not “promising enough.” A candidate may remain available for diagnostic study without becoming a default route.

## 7. Limitations and Threats to Validity

The abstraction does not guarantee that useful candidates exist. If the base model cannot solve a task under any allowed route, an overlay only spends additional compute. If the verifier is weak, more candidates can increase selection error. If candidate generation and verification share failure modes, apparent agreement is not independence.

Content-addressed JSON records improve traceability but do not alone provide authentication, immutability, access control, transactionality, or distributed rollback. Truncated hashes have a larger collision surface than full digests. File paths can become stale. External model endpoints can change behind stable names. A production implementation would require signed manifests, immutable artifact storage, exact model and container digests, atomic activation, audit authorization, and tested rollback.

The formal objective assumes a measurable per-input utility. Many tasks provide only sparse, delayed, subjective, or incomplete feedback. Online proxies can be gamed and may reward verbosity, confidence, or evaluator style rather than truth. Where labels arrive after deployment, promotion must use an offline evidence path and conservative monitoring rather than immediate self-update.

Replay does not guarantee independence. A policy tuned on replay families may learn their artifacts. Holdout can also leak through repeated inspection. Distribution shift can invalidate calibrated activation thresholds and risk estimates. Conformal methods require explicit exchangeability or shift assumptions; violating them invalidates coverage or risk interpretations.

The present implementation is primarily a reporting and gate surface. Its default thresholds are engineering constants, not statistically calibrated values. Budget units are generic and need mapping to real resources. Trajectory measurements are summaries, not proven early-warning signals. The current unit tests are narrow deterministic checks. No claim is made about concurrent writers, partial failures, schema migration, high-volume storage, adversarial inputs, or live service behavior.

Finally, test-time computation has opportunity costs. Additional tokens and model calls consume energy and capacity, increase latency variance, and may disadvantage users whose inputs are systematically classified as difficult. A policy optimized for aggregate utility can allocate resources inequitably. Cost and coverage should therefore be stratified by task, language, domain, accessibility needs, and other relevant groups where lawful and ethically appropriate.

## 8. Ethics and Broader Impact

Adaptive computation can concentrate resources where they are useful, reducing waste relative to uniform scaling. Evidence cards and rollback links can improve accountability. The same machinery can also intensify surveillance, hide differential service quality, or create a misleading aura of verified correctness. A rubric score should never be presented as human or factual validation unless it actually is.

We recommend three governance constraints. Users should be told when an answer received materially different models, tools, or latency-sensitive processing where that difference affects expectations. High-impact domains should require independent domain evaluation and human review rather than autonomous overlay promotion. Logs should minimize sensitive content: stable linkage can often be achieved with scoped identifiers and hashes without retaining raw prompts, retrieved private documents, or personal data indefinitely.

The proposed fail-closed design is meant to preserve agency. An overlay that lacks evidence remains temporary and discardable. It should not silently rewrite base weights, long-term memory, retrieval policy, or user-specific treatment.

## Availability

This manuscript (`manuscript.md`), its typeset PDF (`paper.pdf`), BibTeX citation record (`citation.bib`), and the cohort scope-and-boundary summary ledger (`results/RESULTS.md` and JSON index) are openly archived under the Apache-2.0 License in the USAXSI Public Research repository (https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-08-26_dense-retrieval-and-evidence-substrates) and on the canonical USA Nexus Super Intelligence research portal (https://usaxsi.com/research/papers/adaptive-overlays/). Internal exploratory runner scripts and historical intermediate working snapshots not required to inspect the reported specifications and summary metrics are omitted from this public archive.

## 10. Conclusion

Test-time scaling expands the space of possible answers and routes, but possibility is not selection, and selection is not permission to persist. Adaptive overlays separate these layers. They package extra computation as a temporary, inspectable candidate; measure opportunity, realized selection, cost, and harm; require replay and holdout evidence; retain hard negatives and trajectory failures; and link any later review to provenance and rollback.

The USA Nexus Super Intelligence (XSI) software demonstrates that this evidence boundary can be encoded and tested. It does not yet demonstrate that the overlay improves a real model or retrieval system. Establishing deployment efficacy therefore requires a frozen, matched-budget, held-out comparison in which the selector must realize branch-set value at nontrivial coverage while satisfying tail-risk and provenance gates. Until that evidence exists, the correct status is implemented research infrastructure, unconfirmed efficacy, and no promotion.

## Research and Publication Status

- **Software mechanism:** implemented and locally contract-tested.
- **Scientific utility:** unconfirmed; no accepted independent quality-per-cost campaign.
- **Safety calibration:** not evaluated in this study on a representative deployment distribution.
- **Promotion state:** not promoted; artifact readiness is not deployment authority.
- **Peer review:** not peer reviewed.
- **External submission:** author identity, affiliation, conflict-of-interest statement, and final archival artifact identifiers must be completed before submission.

## References

1. Wang, X., Wei, J., Schuurmans, D., Le, Q. V., Chi, E. H., Narang, S., Chowdhery, A., & Zhou, D. (2023). Self-consistency improves chain of thought reasoning in language models. *International Conference on Learning Representations*. https://arxiv.org/abs/2203.11171
2. Yao, S., Yu, D., Zhao, J., Shafran, I., Griffiths, T. L., Cao, Y., & Narasimhan, K. (2023). Tree of Thoughts: Deliberate problem solving with large language models. *Advances in Neural Information Processing Systems, 36*. https://arxiv.org/abs/2305.10601
3. Snell, C., Lee, J., Xu, K., & Kumar, A. (2025). Scaling LLM test-time compute optimally can be more effective than scaling model parameters. *International Conference on Learning Representations*. https://arxiv.org/abs/2408.03314
4. Ding, D., Mallick, A., Zhang, S., Wang, C., Madrigal, D., Garcia, M. H., Xia, M., Lakshmanan, L. V. S., Wu, Q., & Ruehle, V. (2025). BEST-Route: Adaptive LLM routing with test-time optimal compute. arXiv:2506.22716. https://arxiv.org/abs/2506.22716
5. Zhai, Z., Li, B., Xiao, B., Li, M., & Wang, X. (2026). Adaptive test-time compute allocation for reasoning LLMs via constrained policy optimization. arXiv:2604.14853. https://arxiv.org/abs/2604.14853
6. Ma, S., Gao, B., Jia, X., Qin, S., Li, T., Ma, K., Jia, X., Ren, W., & Liu, Y. (2026). ODAR: Principled adaptive routing for LLM reasoning via active inference. arXiv:2602.23681. https://arxiv.org/abs/2602.23681
7. Uesato, J., Kushman, N., Kumar, R., Song, H. F., Siegel, N., Wang, L., Creswell, A., Irving, G., & Higgins, I. (2022). Solving math word problems with process- and outcome-based feedback. arXiv:2211.14275. https://arxiv.org/abs/2211.14275
8. Lightman, H., Kosaraju, V., Burda, Y., Edwards, H., Baker, B., Lee, T., Leike, J., Schulman, J., Sutskever, I., & Cobbe, K. (2023). Let's verify step by step. arXiv:2305.20050. https://arxiv.org/abs/2305.20050
9. Wan, Y., Fang, T., Li, Z., Huo, Y., Wang, W., Mi, H., Yu, D., & Lyu, M. R. (2026). Inference-time scaling of verification: Self-evolving deep research agents via test-time rubric-guided verification. arXiv:2601.15808. https://arxiv.org/abs/2601.15808
10. Madaan, A., Tandon, N., Gupta, P., Hallinan, S., Gao, L., Wiegreffe, S., Alon, U., Dziri, N., Prabhumoye, S., Yang, Y., Welleck, S., Majumder, B. P., Gupta, S., Yazdanbakhsh, A., & Clark, P. (2023). Self-Refine: Iterative refinement with self-feedback. *Advances in Neural Information Processing Systems, 36*. https://arxiv.org/abs/2303.17651
11. Shinn, N., Cassano, F., Labash, B., Gopinath, A., Narasimhan, K., & Yao, S. (2023). Reflexion: Language agents with verbal reinforcement learning. *Advances in Neural Information Processing Systems, 36*. https://arxiv.org/abs/2303.11366
12. Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). ReAct: Synergizing reasoning and acting in language models. *International Conference on Learning Representations*. https://arxiv.org/abs/2210.03629
13. Yan, H., Che, X., Xu, F., Sun, Q., Ding, Z., Cheng, K., Zhang, J., Qin, T., Liu, J., & Lin, Q. (2026). TIDE: Trajectory-based diagnostic evaluation of test-time improvement in LLM agents. arXiv:2602.02196. https://arxiv.org/abs/2602.02196
14. Geifman, Y., & El-Yaniv, R. (2019). SelectiveNet: A deep neural network with an integrated reject option. *Proceedings of the 36th International Conference on Machine Learning*, 2151–2159. https://proceedings.mlr.press/v97/geifman19a.html
15. Angelopoulos, A. N., Bates, S., Jordan, M. I., & Malik, J. (2024). Conformal risk control. *International Conference on Learning Representations*. https://arxiv.org/abs/2208.02814
