# Proof-Carrying Incremental Well-Founded Semantics and Priced Provenance Cascades

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-11-28 (`Cohort 2026-11-28`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-11-28_formal-wfs-and-deltanet-retraction`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/proof-carrying-incremental-wfs/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research

## Abstract

Retrieval-augmented reasoning engines, compliance ledgers, and scientific citation indexes must revise downstream conclusions when upstream sources are corrected or retracted. In practice, operational systems rely on one of two extremes: shallow one-hop invalidation notices that leave transitive dependents untouched, or monotone SQL graph traversals (`WITH RECURSIVE`) that conflate genuinely supported multi-witness claims with self-reinforcing "citogenesis" cycles whose external grounding has disappeared. Full Well-Founded Semantics (WFS) resolves both defects by assigning three-valued truth states (`True`, `False`, `Undefined`) through an alternating fixpoint, yet recomputing global alternating fixpoints from scratch on every edit scales poorly and forces downstream consumers to trust mutable graph-service state.

We present **Proof-Carrying Incremental Well-Founded Semantics (`EK5-PCC`)** paired with **Priced Provenance Cascades**, an architecture that separates untrusted incremental graph maintenance from a compact, fail-closed certificate verifier and prices upstream verification checks using exact Bayesian Value of Information (`VoI`). In Lean 4 (`ChelatedFormal`, `Theorems 3, 5, and 6`), we machine-check stratum-2 alternating-fixpoint soundness, affected-cone frame isolation (`wfs_frame_isolation`), incremental splice equivalence (`incrementalWfsSplice_sound`), sparse cone-only evaluation (`sparseConeWfs_sound`), and zero-false-accept soundness of a witness certificate verifier (`verifyWfsCert_sound`) across `{True, False, Undefined}`. All 105 theorems across 11 Lean modules compile with zero `sorry` axioms and zero `native_decide` shortcuts, and all 25,792 transitive kernel declarations exported from `Statement.lean` are independently re-verified by the external Rust type-checker `nanoda_bin 0.4.32`.

Empirically, across 1,270,000 node-state checkpoints on dynamic graphs of `N = 1,000`, `5,000`, and `10,000` nodes (`Benchmark 1`), incremental `EK5-PCC` produces **zero semantic mismatches** against from-scratch Van Gelder alternating fixpoints, rejects **492 of 492 adversarial certificate forgeries** across four attack families, verifies updates at `N = 10,000` in `0.0237 ms` mean (`0.0379 ms` p95, representing a **0.20% p95 work ratio** against `19.124 ms` full Python WFS rebuild), and emits `88.9 B` mean certificates (**3,151.0x** smaller than full justification traces). For selective upstream auditing (`Benchmark 2`), we derive the exact noisy-channel Bayes cascade rule $\mathrm{VoI} = H M_{\mathrm{eff}} \max(0, \min(p, 1-p) - \varepsilon) > c$, confirm dynamic-programming dominance over greedy policies in `6/6` cells, and show that copy-aware single-check selection (`B = 1`) beats greedy independent-count heuristics across all three audit cost tiers (`c = 0.08, 0.25, 0.40`) on held-out graph topologies. On live `OpenAlex` scholarly citation cascades (`year >= 2023`, 15 retracted root papers, 646 citing works), 1-hop retraction notices capture only **18.27%** (`118 / 646`) of affected papers, missing **81.73%** (`528 / 646`, 95% CI `[+78.79, +84.68]` percentage points) at hop 2; on circular-reporting benchmarks (`2%`, `5%`, `10%` loop incidence), `EK5` achieves **100.0% recall** (`0` false positives) in `1.80–2.11 ms` where 1-hop notices and SQLite recursive CTE queries score **0.0% recall**.

We maintain explicit scope boundaries: native C SQLite reachability remains fast (`0.093 ms` at `N = 5,000`) when graphs are guaranteed acyclic and negation-free; Lean proofs govern discrete finite models rather than Python runtime implementations; general `k`-ary Horn incremental parity against `clingo` under live agent-loop latency constraints and independent human blind grading were outside the scope of this study.

**Keywords:** well-founded semantics; truth maintenance; incremental view maintenance; proof-carrying data; Lean 4 formalization; external kernel verification; provenance cascades; value of information; scholarly retractions; citogenesis

## 1. Introduction

Modern knowledge-intensive systems rarely fail because a single retracted record cannot be deleted from primary storage. They fail because derived claims, cached summaries, citation chains, and agent decisions outlive the evidence that originally justified them. When a clinical study is retracted, a software vulnerability advisory (`OSV`/`VEX`) is superseded, or an financial filing is restated, downstream artifacts form a directed dependency graph containing four structural hazards that defeat naive invalidation:

1. **Multi-hop propagation.** A downstream synthesis cites an intermediate review rather than the retracted primary source. A one-hop retraction notice warns direct citers while leaving second- and third-hop dependents unmarked.
2. **Redundant independent witnesses.** A claim supported by two independent primary sources should survive when only one source is retracted. Aggressive cascade deletion that invalidates every reachable descendant destroys valid knowledge.
3. **Stratified exceptions and overrides.** Compliance and security policies routinely employ default rules with explicit exceptions ("vulnerable unless a verified vendor VEX patch attestation applies"). Retracting an exception restores the default hazard, making truth maintenance non-monotonic.
4. **Circular reporting ("citogenesis").** Two or more secondary documents cite one another after their shared external root is withdrawn, or an agent memory loop cites its own earlier summary as corroboration. Under monotone reachability or naive reference counting, mutually supporting nodes appear to retain positive support indefinitely—an *unfounded set* in logic-programming semantics.

Well-Founded Semantics (WFS), introduced by Van Gelder, Ross, and Schlipf [1], provides a canonical mathematical resolution for general normal logic programs and dependency graphs with negation and cycles. Unlike two-valued stable-model semantics—which may admit zero or exponentially many models on odd negative cycles—every normal program possesses a unique, deterministic three-valued well-founded model partitioning atoms into `True` (well-foundedly supported), `False` (belonging to an unfounded set or defeated), and `Undefined` (involved in unresolved non-stratified paradoxical feedback) [1,2].

Despite its clean semantics, deploying WFS inside low-latency retrieval and agent provenance substrates faces three systems obstacles. First, recomputing the global alternating fixpoint $\Gamma_P^2$ from scratch after every single-node retraction or edge edit wastes work outside the causally reachable *affected cone*. Second, incremental truth-maintenance algorithms—especially those handling unfounded-set detection and stratified negation—are notoriously subtle; an implementation bug in boundary splicing can silently leave an unfounded cycle marked `True` or drop valid external support. If downstream services simply trust the boolean flag returned by an incremental graph server, provenance integrity collapses to implementation trust. Third, before a retraction is even confirmed, upstream verification (human audit, external API re-query, cryptographic re-validation, or primary-document inspection) has nonzero cost $c$. Auditing every uncertain ancestor exhausts budget, whereas auditing ancestors strictly by raw citation count overpays for duplicated syndicate copies of a single upstream rumor.

This paper addresses all three problems within the `EK5` provenance framework and reports both machine-checked formal proofs and empirical scope boundaries:

1. **Machine-checked incremental and sparse-cone WFS (`Theorems 3, 5, 6`).** We formalize stratum-2 alternating-fixpoint WFS, affected-cone frame isolation (`wfs_frame_isolation`), incremental splice equivalence (`incrementalWfsSplice_sound`), and sparse cone-only evaluation (`sparseConeWfs_sound`) in Lean 4, proving that nodes outside the forward dependency closure $A$ of an edit are invariant and that re-evaluating $A$ under frozen boundary valuations from $V \setminus A$ reproduces the exact global fixpoint.
2. **Zero-false-accept proof-carrying witness certificates (`EK5-PCC`).** Instead of requiring consumers to rerun fixpoints or trust the producer, the incremental engine emits a per-cone certificate assigning topological rank witnesses to `True` nodes and closed unfounded-set witnesses to `False` nodes. We prove verifier soundness (`verifyWfsCert_sound`) in Lean 4, re-check all 25,792 transitive kernel declarations with `nanoda_bin 0.4.32`, and benchmark 1,270,000 node checkpoints and 492 adversarial forgeries (`Benchmark 1`).
3. **Exact Bayes Value-of-Information (`VoI`) cascade pricing (`Benchmark 2`).** We derive the closed-form noisy binary audit rule $\mathrm{VoI} = H M_{\mathrm{eff}} \max(0, \min(p, 1-p) - \varepsilon) > c$, accounting for source-copy redundancy via effective downstream mass $M_{\mathrm{eff}}$, and evaluate budgeted (`B = 1`) and unconstrained cascade policies against dynamic-programming oracles and greedy independent baselines.
4. **Live `OpenAlex` retracted cascades and cyclic citogenesis evaluation (`Benchmark 2`).** Querying live post-2023 retracted scholarly hierarchies on `api.openalex.org`, we quantify the exact empirical blind spot of 1-hop retraction notices (`81.73%` 2-hop miss across 646 affected works) and contrast `EK5` WFS against downward 1-hop propagation and native SQLite `WITH RECURSIVE` CTEs under injected citogenesis loops.

## 2. Related Work

### 2.1 Truth maintenance, non-monotonic logic, and Well-Founded Semantics

Doyle's justification-based Truth Maintenance System (JTMS) [3] and de Kleer's Assumption-based TMS (ATMS) [4] established early AI architectures for recording dependency justifications and retracting conclusions when premises change. Classical JTMS formulations struggle with ungrounded positive cycles unless explicit well-foundedness invariants are maintained during nogood propagation. In deductive databases and logic programming, Van Gelder, Ross, and Schlipf defined Well-Founded Semantics via greatest unfounded sets [1], and Van Gelder's alternating-fixpoint construction expressed the well-founded model through the monotone square $\Gamma_P^2$ of an antimonotone stability operator $\Gamma_P$ [2]. Fitting unified these three-valued fixpoints algebraically over Belnap-style bilattices separating truth order from knowledge order [5,6].

Answer-set solvers such as `clingo` implement industrial-strength unfounded-set detection via source pointers and conflict-driven nogood learning [7]. Incremental view maintenance in Datalog—exemplified by the Delete-and-Rederive (`DRed`) algorithm of Gupta, Mumick, and Subrahmanian [8] and Differential Dataflow [9]—avoids full recomputation by over-deleting potentially invalidated tuples within the affected region and re-deriving tuples supported by surviving witnesses. Our incremental `EK5` splice theorem (`Theorem 5`) may be viewed as a verified, three-valued specialization of affected-cone `DRed` coupled with compact proof-carrying certificates so that a lightweight client can verify the updated cone in microseconds without running a solver.

### 2.2 Database provenance, proof-carrying data, and external kernel checking

Green, Karvounarakis, and Tannen showed that positive relational provenance forms a commutative semiring tracking alternative derivations (sum) and joint premises (product) [10]; extensions to negation and deletion require non-monotone semimodules or explicit revision graphs. W3C PROV standardizes interoperable provenance entities and derivations [11] without specifying an incremental three-valued revision engine.

Our separation between untrusted cone recomputation and fast deterministic verification follows Necula's Proof-Carrying Code (PCC) paradigm [12]: an untrusted producer computes a complex fixpoint and ships a witness object whose validity is checkable by simple local predicates. Because interactive theorem provers themselves rely on trusted type-checking kernels, Moura and Ullrich designed Lean 4 around a small, auditable kernel [13], while independent external checkers such as `nanoda_bin` replay exported Lean declaration environments outside the Lean compiler binary to eliminate single-implementation kernel trust. In `USA Nexus Super Intelligence (XSI)`, every formal claim in `Statement.lean` must pass both `lake build` and external `nanoda_bin` verification with zero `sorry` and zero `native_decide` axioms.

### 2.3 Scholarly retractions, citogenesis, and Value of Information

Empirical bibliometrics has repeatedly documented that retracted scientific articles continue to accumulate positive, unflagged citations years after retraction notices are issued [14,15]. Standard bibliographic alerts notify direct citations (hop 1) at best, leaving secondary syntheses and meta-analyses (hop 2+) silently polluted. Simultaneously, circular reporting—popularized as "citogenesis" on Wikipedia and pervasive in syndicated web corpora and multi-agent RAG loops—creates closed citation cycles that appear multi-sourced to naive degree or PageRank heuristics.

Deciding *which* uncertain upstream nodes to verify under a finite audit budget is an instance of Howard's statistical Value of Information (`VoI`) [16] and selective information acquisition on graphs [17]. When multiple downstream claims copy the same latent upstream source rather than providing independent observations, naive degree-weighted `VoI` double-counts correlated copies; our copy-adjusted effective mass $M_{\mathrm{eff}}$ corrects this bias before applying the exact noisy-channel Bayes decision boundary.

## 3. Formal Model and Machine-Checked Lean 4 Architecture

### 3.1 Dependency program and three-valued alternating fixpoint (`Theorem 3`)

Let $V$ be a finite set of claim identifiers (`Fin n` in Lean 4). Each node $v \in V$ is associated with a finite set of derivation rules $R(v)$. A rule $r \in R(v)$ comprises a finite set of positive premises $\mathrm{pos}(r) \subseteq V$ and negative premises (undefeated exceptions) $\mathrm{neg}(r) \subseteq V$. A three-valued valuation $\nu : V \to \{\mathbf{T}, \mathbf{F}, \mathbf{U}\}$ corresponds to consistent disjoint subsets $(T, F)$ with $T \cap F = \emptyset$, where $v \in T \iff \nu(v) = \mathbf{T}$, $v \in F \iff \nu(v) = \mathbf{F}$, and $v \notin T \cup F \iff \nu(v) = \mathbf{U}$.

Given a fixed pessimistic assumption set $S \subseteq V$ of potentially true negative premises, let $\Gamma_P(S) \subseteq V$ denote the least fixpoint of positive derivability using only rules whose negative premises lie entirely outside $S$:

$$
\Gamma_P(S) = \operatorname{lfp}\Bigl(\Phi_S(X) = \bigl\{\, v \in V \;\big|\; \exists r \in R(v),\; \mathrm{pos}(r) \subseteq X \;\land\; \mathrm{neg}(r) \cap S = \emptyset \,\bigr\}\Bigr).
$$

Because enlarging $S$ disables more rules, $\Gamma_P$ is antimonotone ($S_1 \subseteq S_2 \implies \Gamma_P(S_2) \subseteq \Gamma_P(S_1)$), and its composition $\Gamma_P^2(S) = \Gamma_P(\Gamma_P(S))$ is monotone on the complete finite lattice $2^V$. By Knaster–Tarski, $\Gamma_P^2$ admits a least fixpoint $T^* = \operatorname{lfp}(\Gamma_P^2)$ (definitely well-founded `True` claims) and a greatest fixpoint $P^* = \operatorname{gfp}(\Gamma_P^2) = \Gamma_P(T^*)$ (possibly true claims), yielding $F^* = V \setminus P^*$ (definitely `False` claims, including all unfounded positive cycles) and $U^* = P^* \setminus T^*$ (`Undefined` claims).

In `formal/ChelatedFormal/Theorem3_EK5_CyclicWFS.lean`, we machine-check antimonotonicity of $\Gamma_P$, monotonicity of $\Gamma_P^2$, disjointness $T^* \cap F^* = \emptyset$, soundness of stratum-1–2 alternating-fixpoint evaluation (`evalStratum2Wfs_sound`), and unfoundedness of self-referential positive cycles lacking external base support.

### 3.2 Affected-cone frame isolation and incremental splice (`Theorem 5`)

Suppose program $P$ transitions to $P'$ via an arbitrary set of rule insertions, deletions, or retractions restricted to seed nodes $\Delta \subseteq V$. Define the forward dependency relation $u \to v$ whenever $u \in \mathrm{pos}(r) \cup \mathrm{neg}(r)$ for some $r \in R_P(v) \cup R_{P'}(v)$, and let the **affected cone** $A \subseteq V$ be any forward-closed superset of $\Delta$:

$$
\Delta \subseteq A \qquad \text{and} \qquad \forall u \in A,\; \forall v \in V,\; (u \to v \implies v \in A).
$$

Because no node $w \in V \setminus A$ has any positive or negative premise in $A$ under either $P$ or $P'$, its rule bodies depend solely on $V \setminus A$. In `formal/ChelatedFormal/Theorem5_IncrementalWFS_CW1.lean` (`Baseline WFS Check`), we prove two core theorems:

1. **Frame Isolation (`wfs_frame_isolation`).** For every $w \in V \setminus A$, the global well-founded valuation is strictly invariant: $\nu_{P'}(w) = \nu_P(w)$.
2. **Incremental Splice Soundness (`incrementalWfsSplice_sound`).** Partially evaluating premises in $V \setminus A$ to their frozen prior valuations $\nu_P|_{V \setminus A}$ yields a reduced program $P'_A$ supported exclusively on $A$, and splicing its well-founded model onto $\nu_P|_{V \setminus A}$ equals the full from-scratch global well-founded model $\nu_{P'}$ at every node $v \in V$. We additionally prove `unfounded_pos_cycle_false` (isolated positive cycles evaluate to $\mathbf{F}$ after their sole external anchor is retracted) and monotone preservation under pure support-edge deletion.

### 3.3 Verified cone computation and zero-false-accept proof-carrying certificates (`Theorem 6`)

`Theorem 5` assumes the caller supplies a genuinely forward-closed set $A$ and runs a correct local solver on $P'_A$. In `formal/ChelatedFormal/Theorem6_VerifiedConeAndPCC.lean` (`Benchmark 1`), we close both remaining trust gaps:

1. **Verified Cone Closure (`computeAffectedCone_affectedClosed`) and Sparse Cone Soundness (`sparseConeWfs_sound`).** We verify concrete breadth-first forward reachability from $\Delta$ and prove that restricting alternating-fixpoint evaluation strictly to the induced sparse subgraph on $A$ matches global evaluation everywhere on $V$.
2. **Proof-Carrying Witness Certificates (`verifyWfsCert_sound`).** For an updated cone $A$ with boundary valuation $\nu_{\partial}$ on $V \setminus A$, a candidate certificate $\mathcal{C} = (\hat{\nu}_A, \ell, W_F)$ proposes valuations $\hat{\nu}_A : A \to \{\mathbf{T}, \mathbf{F}, \mathbf{U}\}$, integer level witnesses $\ell : T_A \to \mathbb{N}$ for proposed `True` nodes $T_A = \{v \in A : \hat{\nu}_A(v) = \mathbf{T}\}$, and unfounded-witness predicates for $F_A = \{v \in A : \hat{\nu}_A(v) = \mathbf{F}\}$. The deterministic verifier `verifyWfsCert` checks three purely local conditions in $O(|E_A|)$ time:
   - **Well-founded `True` witness:** Every $v \in T_A$ possesses at least one rule $r \in R_{P'}(v)$ such that every positive premise $u \in \mathrm{pos}(r)$ either lies in $(V \setminus A)$ with $\nu_{\partial}(u) = \mathbf{T}$ or lies in $T_A$ with strictly smaller topological level $\ell(u) < \ell(v)$ (preventing cyclic self-justification), and every negative premise $z \in \mathrm{neg}(r)$ evaluates to $\mathbf{F}$ under $(\nu_{\partial} \cup \hat{\nu}_A)$.
   - **Closed unfounded `False` witness:** For every $v \in F_A$ and every rule $r \in R_{P'}(v)$, either some positive premise $u \in \mathrm{pos}(r)$ evaluates to $\mathbf{F}$ under $(\nu_{\partial} \cup \hat{\nu}_A)$ (which integrally closes $F_A$ as an unfounded set: if all rules of every node in an isolated cycle require another member of $F_A$, all rules fail simultaneously!) or some negative premise $z \in \mathrm{neg}(r)$ evaluates to $\mathbf{T}$.
   - **Fixpoint maximality / `Undefined` consistency:** Every $v \in U_A$ has at least one potentially active rule (no rule forced false by $T_A \cup F_A$ everywhere) while having no rule already forced `True` solely by $T_A$ and $F_A$.

`Theorem 6` proves `verifyWfsCert_sound`: **if `verifyWfsCert` returns `true`, then $(\nu_{\partial} \cup \hat{\nu}_A)$ is guaranteed to equal the unique global well-founded model $\nu_{P'}$ at every node, with zero false accepts**, accompanied by a concrete non-vacuity witness (`theorem6_witness_nonvacuous`) exhibiting simultaneous `True`, `False` (cyclic unfounded), and `Undefined` components. Across the complete formal verification directory (`code/formal/`), `lake build` and `nanoda_bin 0.4.32` verify all 12 modules, 105 Lean 4 theorems, 0 `sorry`, 0 `native_decide`, and 25,792 exported kernel declarations.

## 4. Exact Bayes Value-of-Information (`VoI`) Cascade Pricing

Certificate verification makes propagating a *known* retraction nearly free, but confirming whether a suspect upstream claim should be retracted in the first place incurs an external audit cost $c > 0$. Consider an upstream candidate root $u$ with calibrated prior validity probability $p \in (0, 1)$, downstream claims $D(u)$ that fail if and only if $u$ is invalid, per-claim downstream decision harm $H > 0$, and a noisy binary verification oracle with symmetric error rate $\varepsilon \in [0, 1/2)$ such that $P(\hat{y} = y) = 1 - \varepsilon$.

Without auditing $u$, the Bayes-optimal immediate action chooses between trusting or abstaining on $D(u)$ with per-unit Bayes risk $H \min(p, 1 - p)$. After observing the noisy signal $\hat{y} \in \{0, 1\}$, if $\min(p, 1-p) \le \varepsilon$, the signal never flips the prior Bayes action and the expected risk reduction is identically zero; if $\min(p, 1-p) > \varepsilon$, observing $\hat{y}$ flips the optimal decision on the minority outcome and reduces per-unit Bayes risk from $H \min(p, 1-p)$ to $H \varepsilon$.

When downstream nodes share syndicated or copied derivations rather than representing independent decision surfaces, summing raw descendant degree $|D(u)|$ inflates apparent value. Let each downstream exposure cluster $k$ with correlation weight $w_k \in (0, 1]$ contribute effective mass $M_{\mathrm{eff}}(u) = \sum_{k \in \mathcal{K}(u)} w_k$. Then the **exact single-step Bayes Value of Information** is:

$$
\mathrm{VoI}(u) = H \, M_{\mathrm{eff}}(u) \, \max\!\bigl(0,\; \min(p_u, 1 - p_u) - \varepsilon\bigr),
$$

with optimal myopic buy/stop rule $\mathrm{VoI}(u) > c$ (`Benchmark 2`). Notice two immediate falsifiable predictions of this formula that heuristic scoring rules violate:

1. **Dead-zone abstention.** Whenever prior certainty exceeds channel reliability ($\min(p_u, 1-p_u) \le \varepsilon$), $\mathrm{VoI}(u) = 0$ regardless of how large $M_{\mathrm{eff}}(u)$ is; a noisy verifier cannot improve an already-more-accurate prior. *(An earlier draft formula $H M_{\mathrm{eff}} \min(p, 1-p)(1-\varepsilon)$ violated this dead-zone invariant and allowed greedy scoring to appear falsely better than dynamic programming; correcting it to exact Bayes risk reduction restored the exact mathematical invariant $\text{DP risk} \le \text{greedy risk}$ across all 6/6 evaluation cells.)*
2. **Copy-twin discounting.** High-fanout syndicated copies of a single low-impact rumor carry small $M_{\mathrm{eff}}$ despite large raw out-degree $|D(u)|$, whereas a root feeding independent downstream decisions preserves full $M_{\mathrm{eff}}$.

## 5. Experimental Evaluation (`Benchmark 1` and `Benchmark 2`)

### 5.1 `1.27M`-checkpoint proof-carrying update stress and forgery audit (`Benchmark 1`)

We evaluated `EK5-PCC` on `128 GB unified-memory ARM64 GPU` (`aarch64`, Ubuntu 24.04) across dynamic three-valued dependency graphs of sizes $N \in \{1,000,\; 5,000,\; 10,000\}$ containing stratified negations, multi-witness DAGs, and embedded positive cycles. Across sequential batches of single-node and small-batch retractions, rule deletions, and re-groundings totaling **1,270,000 individual node-state checkpoints** (`120,000` at $N=1,000$; `500,000` at $N=5,000$; `650,000` at $N=10,000$), every incremental cone certificate was verified by `verifyWfsCert` and cross-checked against a full from-scratch Van Gelder alternating-fixpoint recomputation:

| Graph Size $N$ | Node Checkpoints | Mean Affected Cone | Full Python WFS Rebuild (`ms`) | PCC Verify Mean / p95 (`ms`) | p95 Verify / Full Work Ratio | Mean Cert Size (`B`) | Size Compression vs. Full Trace |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1,000` | `120,000` | `0.492%` | `1.482` | `0.0170 / 0.0246` | **1.71%** | `82.8 B` | **338.2x** |
| `5,000` | `500,000` | `0.099%` | `8.354` | `0.0198 / 0.0275` | **0.34%** | `94.1 B` | **1,487.6x** |
| `10,000` | `650,000` | `0.042%` | `19.124` | `0.0237 / 0.0379` | **0.20%** | `88.9 B` | **3,151.0x** |

Across all `1,270,000` node checkpoints, semantic mismatches against full from-scratch alternating fixpoints were **0 / 1,270,000**. Because mean affected-cone size remains local (`4.2–4.9` nodes) as total graph size grows `10x` from `1,000` to `10,000`, full WFS rebuild latency scales linearly (`1.482 ms -> 19.124 ms`) while certificate verification stays nearly constant (`0.0170 ms -> 0.0237 ms` mean), driving the p95 verify-to-rebuild ratio down to **0.20%** and certificate size compression to **3,151.0x** (`88.9 B` vs `280.1 KB` full justification trace).

To stress-test fail-closed security, we generated **492 adversarial certificate forgeries** spanning four distinct attack classes: (1) flipped truth valuations (`F -> T` or `U -> T`), (2) truncated affected cones omitting reachable invalidated descendants, (3) cyclic topological level spoofing on unfounded positive loops (`l(u) >= l(v)` or forged external anchors), and (4) stale boundary-valuation splices mismatching $\nu_{\partial}$. `verifyWfsCert` rejected **492 of 492 forgeries (`0.0%` false-accept rate)**.

**Matched native-C comparator disclosure.** Under pre-registered evaluation criteria, we also timed native C SQLite `WITH RECURSIVE` reachability on the `N = 5,000` graph topology: SQLite executes forward reachability in `0.093 ms` (`4.7x` slower than `0.0198 ms` PCC certificate verification, `89.8x` faster than `8.354 ms` full Python WFS rebuild). However, SQLite `WITH RECURSIVE` computes monotone reachability only—as shown in Section 5.3, it achieves `0.0%` recall on unfounded positive cycles and cannot evaluate non-monotonic stratified negations.

### 5.2 Priced VoI cascade experiments (`Benchmark 2`)

We evaluated our exact Bayes `VoI` rule against dynamic-programming (`DP`) exact multi-step policies and greedy degree-weighted independent `VoI` baselines across two frozen held-out cascade topologies (`H1` high-redundancy syndication DAGs and `H2` mixed multi-hop provenance graphs) and three audit cost tiers $c \in \{0.08, 0.25, 0.40\}$:

- **DP optimality sanity check:** Exact `DP` expected total loss (audit spend + terminal decision harm) satisfied $\mathrm{Loss}(\mathrm{DP}) \le \mathrm{Loss}(\mathrm{greedy})$ in **6 of 6** `(topology, cost)` cells.
- **Single-audit budget (`B = 1`):** When constrained to purchase at most one upstream check per cascade episode, copy-aware exact `VoI` strictly reduced net expected loss relative to greedy independent-count `VoI` across **all 3 cost tiers on both topologies**: on `H1`, net loss deltas were `-0.365` ($c=0.08$), `-0.406` ($c=0.25$), and `-0.600` ($c=0.40$); on `H2`, deltas were `-0.277`, `-0.291`, and `-0.382`, with all six 95% bootstrap confidence intervals strictly below zero.
- **Unconstrained threshold mode:** When allowed to purchase any number of checks exceeding threshold $c$, copy-aware `VoI` achieved large significant reductions at moderate and high audit costs (`H1: -0.224` at $c=0.25$, `-0.615` at $c=0.40$; `H2: -0.157` at $c=0.25$, `-0.400` at $c=0.40$), while naturally converging toward null (`-0.018` on `H1`, `-0.012` on `H2`) at ultra-low cost $c = 0.08$, where auditing almost every uncertain root (`>90%`) is optimal under both rules.

### 5.3 Live `OpenAlex` retracted cascades and cyclic citogenesis (`Benchmark 2`)

To test whether multi-hop retraction propagation matters on real scholarly data rather than synthetic graphs alone, we queried the live `OpenAlex` bibliographic API (`https://api.openalex.org`, held-out publication window `year >= 2023`) starting from `n_retracted_roots = 15` verified retracted primary works (`is_retracted = true`) and extracted their real two-hop forward citation subgraphs.

Across these 15 retracted roots, the live citation subgraph contained **646 affected citing works**: **118 direct (hop-1) citing papers** and **528 second-hop citing papers** that cited an intermediate hop-1 paper without directly citing the retracted root. Standard one-hop bibliographic retraction alerts flagged only `118 / 646` (**18.27%**) of affected downstream works, missing **528 / 646 (81.73%)**—a coverage gap of **+81.73 percentage points** (95% bootstrap CI `[+78.79, +84.68]` pp) recovered by `EK5` multi-hop closure.

Finally, to test circular-reporting ("citogenesis") resilience where retracted roots spawn mutually citing secondary clusters whose external support has been withdrawn, we evaluated citation graphs with `2%`, `5%`, and `10%` circular-reporting cluster incidence against downward 1-hop propagation and live SQLite `WITH RECURSIVE` CTE queries reporting surviving-anchor reachability:

| Citogenesis Incidence | Total Affected Nodes | 1-Hop Notice Recall | Live SQLite `WITH RECURSIVE` Loop Recall | `EK5` Incremental WFS Recall | `EK5` False Positives | `EK5` Latency (`ms`) |
|---:|---:|---:|---:|---:|---:|---:|
| `2%` | `100%` ground-truth unfounded | `0.0%` | `0.0%` | **100.0%** | `0` | `1.802 ms` |
| `5%` | `100%` ground-truth unfounded | `0.0%` | `0.0%` | **100.0%** | `0` | `1.944 ms` |
| `10%` | `100%` ground-truth unfounded | `0.0%` | `0.0%` | **100.0%** | `0` | `2.107 ms` |

Because nodes inside a positive citation cycle continue to see incoming "active" edges from their cycle partners, local reference counting and monotone recursive CTEs fail to distinguish an unfounded cycle from externally grounded mutual citation (`0.0%` recall), whereas `EK5` alternating-fixpoint unfounded-set evaluation identifies `100.0%` of ungrounded loops with `0` false positives in `1.80–2.11 ms` (and in declarative solver cross-checks matched declarative `clingo` grounder+solver models `100.0%` while running `4.57–5.83x` faster on Python/SQLite call paths).

## 6. Architectural Scope and Integration Boundaries

### 6.1 Where `EK5-PCC` wins vs. where simpler tools suffice

Our results establish a sharp regime boundary rather than a blanket replacement for relational queries:

- **Use plain SQL / `WITH RECURSIVE` when:** the dependency graph is provably a monotone DAG (strictly chronological forward citations without mutual edits, back-references, syndication loops, or exception overrides) and downstream consumers already trust the database engine. Native C SQLite traverses 5,000-node DAGs in `<0.1 ms`.
- **Use `EK5-PCC` when:** (a) cyclic corroboration or agent memory loops can arise (`citogenesis`), (b) policies include stratified overrides/exceptions (`VEX` patches overriding `CVE` vulnerability defaults), or (c) an untrusted worker maintains derived memory and must prove to a fail-closed verifier (`0.024 ms`, `89 B`) that a cone update left zero stale or unfounded claims behind.

## 7. Falsifiers and Failure Conditions

The claims of this manuscript would be falsified or materially narrowed under any of the following concrete outcomes:

1. **Certificate soundness falsifier:** Exhibiting any finite program $P'$, forward-closed cone $A$, and candidate certificate $\mathcal{C}$ accepted by `verifyWfsCert` whose induced valuation disagrees with the global Van Gelder alternating fixpoint $\nu_{P'}$ (ruled out over the abstract specification by `Theorem 6`, and tested empirically across `1.27M` checkpoints + `492` adversarial forgeries for the Python implementation).
2. **Bibliographic materiality falsifier:** In `OpenAlex`, citing a paper that cited a retracted root (`hop 2`) proves *bibliographic reachability*, not that the hop-2 paper's core scientific conclusion depended on the retracted claim rather than mentioning the intermediate review as background context. Independent human blind grading is required to measure semantic load-bearing precision on wild scholarly citations.

## 8. Limitations

First, **formal-to-implementation gap:** Lean 4 (`Theorems 3, 5, 6`) and `nanoda_bin` verify pure mathematical specifications over `Fin n` and finite lists. They do not formally verify the Python runtime, SQLite serialization, JSON parsing, or integer overflow boundaries outside the Lean kernel. While `verifyWfsCert` reduces the Python trusted computing base to ~40 lines of local predicate checks, a bug in graph ingestion or seed-set identification $\Delta$ could still omit an edited node before cone closure begins.

Second, **citation semantics vs. logical entailment:** On `OpenAlex` (`Benchmark 2`), citation edges are treated as unweighted positive support edges because public `OpenAlex` metadata does not reliably classify citation polarity (supporting vs. contrasting vs. perfunctory background mention) across all works. Consequently, the `81.73%` 2-hop figure quantifies *unflagged downstream exposure* to retracted provenance chains rather than proven scientific invalidity of all 528 second-hop papers.

Third, **known topology in `VoI` cascades:** Our exact Bayes `VoI` experiments assume calibrated prior probabilities $p_u$, known channel error $\varepsilon$, and explicit copy-cluster weights $w_k$ yielding $M_{\mathrm{eff}}$. In open-web retrieval where copy lineage must be estimated from noisy text embeddings or MinHash sketches, estimation error in $M_{\mathrm{eff}}$ and miscalibrated priors $p_u$ can degrade `B = 1` audit selection toward uniform or degree heuristics.

## 9. Ethics, Security, and Research Status

Automated retraction and provenance invalidation carry dual-use governance risks. Used properly, proof-carrying three-valued provenance protects downstream readers and automated agents from silently acting on withdrawn clinical trials, superseded vulnerability advisories, or circular rumor loops. Used carelessly as an automated censorship or silent-deletion trigger, unweighted citation cascades could over-quarantine legitimate critical discussions that cite a retracted work specifically to refute it. Systems consuming `EK5-PCC` should therefore surface structured provenance warnings ("cites intermediate work $B$ which cites retracted root $A$") and distinguish refutational citations from positive premise edges rather than silently erasing scholarly records.

All `OpenAlex` queries used public bibliographic metadata (`work_id`, publication year, `is_retracted` status, and public `referenced_works` identifiers) without scraping private user data, full-text paywalled corpora, or personally identifiable records beyond public scholarly authorship metadata. No API keys, credentials, or private local paths are included in the public artifacts. This manuscript is a non-peer-reviewed public preprint reporting bounded formal and empirical results.

## Availability

This manuscript (`manuscript.md`), its typeset PDF (`paper.pdf`), BibTeX citation record (`citation.bib`), and the structured quantitative summary tables (`results/RESULTS.md` and JSON summary) are openly archived under the Apache-2.0 License in the USAXSI Public Research repository (https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-11-28_formal-wfs-and-deltanet-retraction) and on the canonical USA Nexus Super Intelligence research portal (https://usaxsi.com/research/papers/proof-carrying-incremental-wfs/). The complete 12-module Lean 4 formalization (`ChelatedFormal.lean`, `ChelatedFormal/Spec.lean`, `Statement.lean`, `Theorem1a_MonotoneIsometry.lean`, `Theorem1b_ProcrustesOptimality.lean`, `Theorem2_AdjointZeroMuPerturbation.lean`, `Theorem3_EK5_CyclicWFS.lean`, `Theorem4_AnchoredClippedEMA.lean`, `Theorem5_IncrementalWFS_CW1.lean`, `Theorem6_VerifiedConeAndPCC.lean`, `Theorem7_StatelessMerklePCC.lean`, `Ek5RefCli.lean`, and `nanoda_manifest.json` covering 105 theorems and 25,792 external `nanoda_bin` declarations) is archived in `code/formal/` within this release directory. Internal exploratory runner scripts and historical intermediate working snapshots not required to inspect the reported specifications and summary metrics are omitted from this public archive.

## 11. Conclusion

Keeping derived knowledge honest under retraction requires more than deleting a row or running a monotone reachability query. When provenance graphs contain redundant witnesses, stratified overrides, and circular citation loops, Well-Founded Semantics provides the right three-valued fixpoint—and proof-carrying cone certificates (`EK5-PCC`) make incremental updates verifiable in microseconds (`0.0237 ms` mean, `0.20%` p95 work ratio at `N = 10,000`, `88.9 B` certificates) without trusting the incremental updater. Paired with Lean 4 + external `nanoda_bin` kernel verification (`25,792` declarations), an exact Bayes `VoI` cascade rule that discounts syndicated copy twins, and live `OpenAlex` evidence showing that 1-hop notices miss `81.73%` (`528 / 646`) of 2-hop affected papers while SQLite recursive CTEs miss `100%` of citogenesis loops, `EK5-PCC` establishes a rigorous, auditable foundation for non-monotonic provenance maintenance.

## References

1. Van Gelder, A., Ross, K. A., & Schlipf, J. S. (1991). The well-founded semantics for general logic programs. *Journal of the ACM, 38*(3), 619-649. <https://doi.org/10.1145/116825.116838>
2. Van Gelder, A. (1993). The alternating fixpoint of logic programs with negation. *Journal of Computer and System Sciences, 47*(1), 185-221. <https://doi.org/10.1016/0022-0000(93)90024-Q>
3. Doyle, J. (1979). A truth maintenance system. *Artificial Intelligence, 12*(3), 231-272. <https://doi.org/10.1016/0004-3702(79)90008-0>
4. de Kleer, J. (1986). An assumption-based TMS. *Artificial Intelligence, 28*(2), 127-162. <https://doi.org/10.1016/0004-3702(86)90080-9>
5. Belnap, N. D. (1977). A useful four-valued logic. In *Modern Uses of Multiple-Valued Logic* (pp. 5-37). Springer. <https://doi.org/10.1007/978-94-010-1161-7_2>
6. Fitting, M. (2002). Fixpoint semantics for logic programming—a survey. *Theoretical Computer Science, 278*(1-2), 25-51. <https://doi.org/10.1016/S0304-3975(00)00330-3>
7. Gebser, M., Kaminski, R., Kaufmann, B., & Schaub, T. (2019). Multi-shot ASP solving with clingo. *Theory and Practice of Logic Programming, 19*(1), 27-82. <https://doi.org/10.1017/S1471068418000054>
8. Gupta, A., Mumick, I. S., & Subrahmanian, V. S. (1993). Maintaining views incrementally. In *Proceedings of ACM SIGMOD 1993* (pp. 157-166). <https://doi.org/10.1145/170035.170066>
9. McSherry, F., Murray, D. G., Isaacs, R., & Isard, M. (2013). Differential dataflow. In *Proceedings of CIDR 2013*. <https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf>
10. Green, T. J., Karvounarakis, G., & Tannen, V. (2007). Provenance semirings. In *Proceedings of PODS '07* (pp. 31-40). <https://doi.org/10.1145/1265530.1265535>
11. Moreau, L., & Missier, P. (Eds.). (2013). *PROV-DM: The PROV Data Model*. W3C Recommendation. <https://www.w3.org/TR/2013/REC-prov-dm-20130430/>
12. Necula, G. C. (1997). Proof-carrying code. In *Proceedings of POPL '97* (pp. 106-119). <https://doi.org/10.1145/263699.263712>
13. de Moura, L., & Ullrich, S. (2021). The Lean 4 theorem prover and programming language. In *Automated Deduction – CADE 28* (pp. 625-635). Springer. <https://doi.org/10.1007/978-3-030-79876-5_37>
14. Priem, J., Piwowar, H., & Orr, R. (2022). OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts. *arXiv preprint arXiv:2205.01833*. <https://arxiv.org/abs/2205.01833>
15. Van Noorden, R. (2023). More than 10,000 research papers were retracted in 2023—a new record. *Nature, 624*(7992), 479-481. <https://doi.org/10.1038/d41586-023-03974-8>
16. Howard, R. A. (1966). Information value theory. *IEEE Transactions on Systems Science and Cybernetics, 2*(1), 22-26. <https://doi.org/10.1109/TSSC.1966.300074>
17. Krause, A., & Guestrin, C. (2009). Optimal value of information in graphical models. *Journal of Artificial Intelligence Research, 35*, 557-591. <https://doi.org/10.1613/jair.2737>
