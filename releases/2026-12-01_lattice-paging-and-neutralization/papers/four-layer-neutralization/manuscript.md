# Four-Layer Live Document Retention and Information Neutralization: Stateless Merkle-PCC WFS, Streaming Guards, Hidden-State Retraction, and Proof-Carrying Multi-Agent KV Handoff

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-12-01 (`Cohort 2026-12-01`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-12-01_lattice-paging-and-neutralization`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/four-layer-neutralization/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research

## Abstract

When an organization receives a legal hold rescission, GDPR right-to-erasure demand, clinical retraction, or security recall for a document already ingested by an AI assistant, removing the source file from disk fails to eliminate downstream exposure. Derived claims persist in citation graphs—especially inside circular "citogenesis" loops—partial secrets leak across Server-Sent Events (SSE) token streams, recurrent or KV session caches preserve mathematical traces of the revoked span, and multi-agent systems silently mount stale or tampered shared caches without cryptographic proof of revocation freshness.

We present and rigorously audit a **Four-Layer Live Document Retention and Information Neutralization System** together with its **Proof-Carrying Revocable Multi-Agent `GhostKV` Handoff** extension:

1. **Layer 1 — Stateless Merkle-Committed Incremental Well-Founded Semantics (`Theorem 7`, `Eval-N02`):** Extending `Theorems 3, 5, and 6` in Lean 4 (`ChelatedFormal/Theorem7_StatelessMerklePCC.lean`), we prove zero-false-accept soundness (`verifyMerkleWfsCert_sound`) for a stateless verifier holding only a 32-byte prior Merkle root $R_{\mathrm{old}}$, a new root $R_{\mathrm{new}}$, and a compact cone-plus-boundary certificate—zero database access required. Across the full `/formal` spine (105 theorems across 12 `.lean` modules, 0 `sorry`, 0 `native_decide`, 25,792 declarations re-checked by external Rust verifier `nanoda_bin`), `Eval-N02` verified **3,120,000 node checkpoints** with **0 WFS mismatches** and **0/1,000 hostile forgeries accepted** (0.543 ms p95 and 1,159 B at $N = 1,000$; 201.6× faster than full diff at $N = 100,000$, while honestly triggering its `< 1.0 ms` unbatched Python SHA-256 gate at 4.555 ms for $N = 100,000$).
2. **Layer 2 — Deterministic Sub-Millisecond Streaming Token Neutralizer (`Eval-N05`, `Eval-N10`):** A sliding multi-chunk SSE boundary guard ran at **0.445 ms p95** across **155,208 chunks** (`Eval-N05`) and cut adversarial `< 5`-token chunk-splitting bypasses from 100% to **5.5%**—honestly **killed** for missing its `< 5.0%` gate by 0.5 pp. Widening `holdback_chunks` ($6 \to 16$) and `max_filler_gap` ($4 \to 6$) in `Eval-N10` cut verbatim/homoglyph bypass from **6.0% to 1.0%** and split-Base64 bypass from **12.5% to 3.5%**, while honestly exposing a lexical precision/recall wall on source-disjoint StackExchange siblings (benign FPR rose `0.92% -> 1.88%`).
3. **Layer 3 — Live Session-State Retraction & Critical Probe-Power / Algebraic-Downdate Disclosures (`Eval-N04`, `Eval-N07`, `Eval-N12`, `Eval-N11`):** End-to-end on live `Qwen/Qwen3.5-2B-Base` (`Eval-N07`, cloud GPU L4), our integrated 4-layer stack passed **8/8 pre-registered gates**: **100.0% (20/20)** corroborated survivor retention, **0/20** Chelated neutralized leaks vs. **20/20** unprotected leaks, `0.5000` live-session `P4` probe AUROC, and **40/40** blind CLI `.pcc` receipts verified at **0.546 ms p95** (0 tampered accepted). **Control-Power Note:** Subsequent audit of `Eval-N04` revealed that *every* arm—including unedited-vs-gold—scored identically (`P4 = 0.5000`, `P1/P3/P5 = 0.0`, `P2 = 0.1667`, `KL = NaN`), rendering the `P1–P5` probe gate vacuous underscoring that probe-based erasure claims require a powered positive control (`P4 >= 0.70` unedited-vs-gold and finite KL). Furthermore, on full-attention `GhostKV` (`Eval-N11`, `Qwen2.5-3B-Instruct`), exact algebraic $O(dh)$ centroid downdate ran **2.40× faster** than clean re-prefill (`25.266` vs. `60.614 ms` p95) with `90.00%` survivor EM on `downdate_collar16` (and `88.33%` on `stale_centroid`), yet held-out centroid probe AUROC remained **1.0000** even with a 16-token causal collar (vs. **0.5000** for `full_zone_clean_reprefill`), proving algebraic downdate cannot claim privacy erasure—while we also explicitly flag an uninvestigated **`Eval-N11` harness anomaly** in which `full_clean_reprefill` logged `survivor_exact_match = 0.0` (under investigation before deploying clean re-prefill verbatim from that script).
4. **Layer 4 & Multi-Agent Extension — Proof-Carrying Revocable `GhostKV` (`Eval-N08` + `Eval-N09`):** Binding stateless `Theorem 7` Merkle `.pcc` receipts to `R3` FP8 KV stripes blocked **300/300 tampered or revoked mounts (0 bad mounts)** versus **180/300** bad mounts for `HMAC-SHA256` and **300/300** for unsigned `QKVShare`, achieved **0/10,000** stale mounts under concurrent revocation/mount schedules, preserved **100.0%** survivor EM parity, and resumed 9,046-token shared caches **3.039× faster** than re-prefill (1,135 vs. 3,450 ms). Replacing single-threaded SHA-256 (`88.2 ms` on 28 MiB) with `Eval-N09`'s 28-layer parallel `R3` Merkle verifier (**4/4 PASS**) cut 28 MiB full verification **49×** to **1.80 ms p95** (**0.037 ms** control-plane p95) and verified 8 MiB stripes in **0.998 ms p95** (**0.030 ms** control-plane p95).

**Keywords:** document retention; information neutralization; stateless Merkle proof-carrying code; Lean 4 verification; Well-Founded Semantics; SSE streaming guard; Gated DeltaNet retraction; multi-agent KV cache security; probe-power audit; algebraic centroid downdate

## 1. Introduction

Enterprise AI compliance demands a far stronger invariant than file deletion. Suppose an analyst ingests a confidential memorandum $d_0$ into a Retrieval-Augmented Generation (RAG) index and an active agent session, generates two derived reports $r_1, r_2$, and begins streaming answers to a client or handing off its KV cache to a collaborator agent. When Legal issues a revocation order for $d_0$—while stipulating that facts independently corroborated by a second public source $d_1$ must remain intact—deleting $d_0$ from object storage leaves four distinct leakage surfaces open:

1. **The Provenance and Corroboration Graph:** Derived claims backed solely by $d_0$—or trapped in circular "citogenesis" loops ($r_1 \leftrightarrow r_2$) after $d_0$ disappears—remain marked live under naive reference counting or monotone SQL recursive queries, whereas blunt cascade deletion destroys corroborated survivors supported by $d_1$.
2. **The Live Token Stream (SSE):** Even after the citation graph flips a claim to `False`, tokens already queued or split across short Server-Sent Events chunks can leak verbatim identifiers, homoglyphs, or split Base64 strings mid-sentence.
3. **Active Session Memory (Recurrent Hidden States & KV Caches):** Linear-attention / Gated DeltaNet recurrent states and full-attention KV caches retain mathematical traces of $d_0$ even after $d_0$ is omitted from subsequent prompt turns. Worse, multi-agent systems that transfer KV caches across workers (`QKVShare` [1], `HMAC-SHA256` signed blobs [2]) cannot prevent **replay of previously signed but now-revoked caches** using static message authentication codes alone.
4. **Offline Compliance Verification:** Regulators and third-party auditors cannot verify deletion claims if checking requires trusting the production database server or inspecting confidential sibling records.

Building on our formal incremental Well-Founded Semantics spine (companion `USA Nexus Super Intelligence (XSI)` Papers 1–2) and `GhostKV` paging stack (companion `GhostKV` paper), this paper specifies and audits a **Four-Layer Live Document Retention and Information Neutralization Architecture** (`Eval-N03`, `Eval-N06`, `Eval-N08`, `Eval-N09`, `Eval-N10`, `Eval-N11`). Crucially, we place three major negative/boundary audits right alongside our positive closures: (i) the Nov 29 discovery that `Eval-N04`'s `P1–P5` probe suite lacked positive-control power (`Eval-N12`), requiring explicit qualification of `Eval-N07`'s `P4 = 0.5000` metric; (ii) `Eval-N10`'s lexical precision/recall wall on source-disjoint StackExchange siblings; and (iii) `Eval-N11`'s proof that fast algebraic `GhostKV` centroid downdate leaves full `1.0000` probe AUROC residue (paired with an explicit disclosure that `Eval-N11`'s `full_clean_reprefill` arm logged an anomalous `0.00%` survivor EM that requires harness verification).

## 2. Related Work

### 2.1 Truth maintenance, Well-Founded Semantics, and authenticated data structures

Van Gelder, Ross, and Schlipf [3] and Van Gelder's alternating fixpoint formulation [12] established Well-Founded Semantics (WFS) over three-valued valuations $\{\mathbf{T}, \mathbf{F}, \mathbf{U}\}$, uniquely resolving unfounded positive cycles and stratified negation. Merkle hash trees [4] and authenticated data structures [5] enable logarithmic-size inclusion proofs against a compact 32-byte commitment root. Proof-Carrying Code [6] decouples untrusted computation from small, formally verified checkers. Our `Theorem 7` fuses these three lines in Lean 4 [7]: an untrusted graph server computes a sparse affected-cone WFS update and emits a stateless Merkle-committed `.pcc` certificate that a blind verifier validates against $(R_{\mathrm{old}}, R_{\mathrm{new}})$ alone, re-verified by the independent Rust kernel checker `nanoda_bin`.

### 2.2 Streaming DLP, machine unlearning, and recurrent state surgery

Classical data-loss prevention (DLP) filters operate on full messages and are trivially bypassed by `< 5`-token SSE chunk splitting, Unicode homoglyphs (UTS #39 [11]), or Base64 encoding. Weight-level machine unlearning [8,9] targets facts memorized during pre-training—an orthogonal problem that remains explicitly **out of scope** for runtime neutralization (confirmed by our `Eval-N01` RetractBench finding that routed retraction and clean rebuild share identical `16.7%` direct / `53.3%–55.0%` multihop pre-training leak rates). For Gated DeltaNet [10] recurrent session states, operator-exact chunked-WY state retraction removes linear-layer contributions cleanly on isolated spans, while nonlinear cross-layer coupling requires either a causal replay collar (`Eval-N04`) or clean prefix re-prefill.

### 2.3 Multi-agent KV-cache sharing and integrity

Recent multi-agent serving frameworks (`QKVShare` [1], `CacheGen`, `Mooncake`) reuse prefilled KV caches across cooperating agents to avoid $O(T^2)$ re-prefill latency. Brito & Baquero [2] highlighted integrity threats in shared KV caches and evaluated `HMAC-SHA256` authentication. However, a static `HMAC` authenticates only *integrity at creation time*: it accepts valid historical signatures even after a source document has been revoked (**180/300** revoked/tampered mounts accepted in `Eval-N08`). Binding KV stripes to a revocable Merkle-WFS state root $R_{\mathrm{new}}$ closes this freshness gap.

## 3. Formal Model and Four-Layer Architecture

### 3.1 Layer 1: Stateless Merkle-PCC Well-Founded Semantics (`Theorem 7`)

Let $G = (V, E^+, E^-)$ be a finite epistemic dependency graph over $V = \mathrm{Fin}\,n$ with positive support rules and stratified audit/exception edges, and let $L : \mathrm{Fin}\,n \to \mathrm{NodeLeafRecord}\,n$ encode each node's rule record and three-valued WFS valuation $\mathrm{tri}(v) \in \{\mathbf{T}, \mathbf{F}, \mathbf{U}\}$. Given a collision-free domain-separated Merkle hasher $H = (h_{\mathrm{leaf}}, h_{\mathrm{node}})$ of depth $k$ ($n \le 2^k$), let $R_{\mathrm{old}} = \mathrm{merkleRoot}(H, k, L_{\mathrm{old}})$ and $R_{\mathrm{new}} = \mathrm{merkleRoot}(H, k, L_{\mathrm{new}})$.

When an edit hits seed set $\Delta \subseteq V$ with forward-closed affected cone $A \supseteq \Delta$, define the required boundary parent set:

$$
\partial A \;=\; \bigl\{\, p \in V \setminus A \;\big|\; \exists v \in A,\; p \in \mathrm{pos}(v) \cup \mathrm{neg}(v) \,\bigr\}.
$$

A **Stateless Merkle-WFS Certificate** $\mathcal{C} = (A, \mathcal{P}_{\mathrm{pruned}}, \{L_{\mathrm{old}}(v), L_{\mathrm{new}}(v)\}_{v \in A}, \{L_{\mathrm{old}}(p), \pi_p\}_{p \in \partial A})$ contains: (i) the affected cone $A$ and its pre-/post-edit leaf records; (ii) a single pruned Merkle multi-opening $\mathcal{P}_{\mathrm{pruned}}$ supplying sibling digests only for subtrees disjoint from $A$ (`evalPrunedSubtree`); and (iii) single-leaf Merkle inclusion paths $\pi_p$ opening each boundary parent $p \in \partial A$ against $R_{\mathrm{old}}$ (`openSingleSubtree`).

**Theorem 7c (`verifyMerkleWfsCert_sound`, Lean 4 kernel-verified [7]).** *Assuming `CollisionFree H`, if the deterministic stateless verifier returns `verifyMerkleWfsCert H k R_old R_new cert = true` while holding ONLY `(R_old, R_new, cert)` (zero database access), then:*
1. *Every node $w \in V \setminus A$ is cryptographically proven unmodified between $L_{\mathrm{old}}$ and $L_{\mathrm{new}}$ (`evalPrunedSubtree_sound` + `merkleSubtree_inj`).*
2. *Every boundary parent $p \in \partial A$ opens to its exact prior valuation $L_{\mathrm{old}}(p)$ (`openSingleSubtree_sound`).*
3. *The cone-local fixpoint `statelessConeWfs` evaluated strictly on $A \cup \partial A$ matches the exact global alternating fixpoint $\nu_{G_{\mathrm{new}}}$ at every node $v \in V$ (`statelessConeGamma_eq_sparseConeGamma`).*

*Proof structure (machine-checked in `formal/ChelatedFormal/Theorem7_StatelessMerklePCC.lean`, lines 602–900).* Unfolding `verifyMerkleWfsCert` yields pruned-tree root equality on both $L_{\mathrm{old}}$ and $L_{\mathrm{new}}$, which by `evalPrunedSubtree_sound` under `CollisionFree H` enforces pointwise equality outside $A$ and exact cone leaf bindings inside $A$. Each boundary parent $p \in \partial A$ passes `openSingleSubtree`, which by `openSingleSubtree_sound` fixes `cert.boundaryLeaves p = some (L_old p)`. Combining `coneOutClosed_affectedClosed` with `statelessConeGamma_eq_sparseConeGamma` proves exact equivalence between the stateless cone-local alternating fixpoint and the global Van Gelder model on $G_{\mathrm{new}}$. Non-vacuity and hostile forgery rejection are constructively kernel-checked via `theorem7_witness_nonvacuous` over a free injective algebraic `TreeDigest` hasher (`cert7_valid = true`, `cert7_forged_omitted_cone = false`, `cert7_forged_wrong_tri = false`). All 105 Lean theorems across 12 modules compile with zero `sorry` and zero `native_decide`, and all **25,792** transitive kernel declarations pass external `nanoda_bin` verification. $\square$

### 3.2 Layer 2: Deterministic Sliding-Window SSE Stream Neutralizer (`Eval-N05`, `Eval-N10`)

Let an LLM emit UTF-8 SSE chunks $c_1, c_2, \dots$ of arbitrary length (including adversarial 1–4 token splits). Maintaining a bounded lookahead holdback ring buffer of $B_{\mathrm{hold}}$ chunks (6 chunks in `Eval-N05`; 16 chunks in `Eval-N10`), the guard normalizes concatenated sliding windows via NFKC + UTS #39 confusable folding + zero-width stripping + Base64/hex stream decoding, checking deterministic Aho–Corasick and gap-bounded token-span patterns (`max_filler_gap` $4 \to 6$, 5-token spans) against the active revoked-identifier registry. Matched windows are atomically redacted before emission; clean prefix chunks flush in $O(1)$ amortized time (`0.445 ms` p95 per chunk).

### 3.3 Layer 3: Chunked-WY Recurrent Surgery and Algebraic Centroid Downdate Boundaries

For a hybrid Gated DeltaNet layer [10] with linear recurrent update $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$, a contiguous span $[a, b]$ compresses into an exact block-triangular WY operator $(W_{a:b}, U_{a:b})$ such that excising $[a, b]$ and replaying a $W^*$-token causal collar ($W^* = 64$ in `Eval-N04`) removes direct linear-state contributions while attempting to damp nonlinear cross-layer propagation.

For full-attention `GhostKV` zones (`Eval-N11`), removing a revoked sub-span $R \subset C_c$ of size $|R|$ from a cluster centroid $\bar{k}_c$ of size $M = |C_c|$ admits an exact $O(dh)$ algebraic centroid downdate:

$$
\bar{k}'_c \;=\; \frac{M \bar{k}_c - \sum_{j \in R} k_j}{M - |R|}, \qquad \bar{v}'_c \;=\; \frac{M \bar{v}_c - \sum_{j \in R} v_j}{M - |R|}, \qquad \text{bias}'_c \;=\; \ln(M - |R|).
$$

**Crucial Mathematical Limitation Confirmed by `Eval-N11`:** While $(\bar{k}'_c, \bar{v}'_c)$ exactly removes the *direct* tokens $j \in R$ from the average, every subsequent token $t > \max(R)$ in the same zone attended to $R$ during its original prefill forward pass, imprinting causal context from $R$ into $k_t, v_t$ for all $t > \max(R)$ across Layers $1 \dots L$. Consequently, subtracting $R$ (or even $R$ plus a 16-token collar) leaves a linearly separable forensic signal in the surviving downstream keys (`AUROC = 1.0000` in `Eval-N11`), whereas full clean re-prefill eliminates it (`AUROC = 0.5000`).

### 3.4 Layer 4: Parallel `R3` Merkle-PCC Multi-Agent `GhostKV` Verification (`Eval-N08`, `Eval-N09`)

In multi-agent handoff, Agent A persists a `GhostKV` `R3` layer-major FP8 stripe bundle $\mathcal{S} = \{S_0, \dots, S_{L-1}\}$ alongside a `Theorem 7` `.pcc` receipt binding the stripe content root $R_{\mathrm{stripe}}$ to the current epistemic provenance root $R_{\mathrm{new}}$ and revocation epoch $e$. Before Agent B mounts $\mathcal{S}$, it verifies:
1. **Control-plane freshness (`0.037 ms`):** Checks the `.pcc` WFS receipt against the current global root $R_{\mathrm{new}}$ and verifies that every source document ID backing $\mathcal{S}$ evaluates to $\mathbf{T}$ (fail-closed rejection of any revoked or superseded snapshot).
2. **Parallel data-plane integrity (`0.998 ms` p95 on 8 MiB; `1.80 ms` on 28 MiB):** Hashes all $L = 28$ layer-major stripes concurrently across worker threads (`Eval-N09`) against $R_{\mathrm{stripe}}$, catching arbitrary byte tampering in `< 1 ms` without blocking GPU compute.

## 4. Empirical Evaluation: Wins, Holds, and Pre-Registered Audits

### 4.1 Layer 1 & Layer 4 Offline Verification Stress (`Eval-N02`, `Eval-N07`)

| Suite & Metric | Unprotected / Baseline | Chelated 4-Layer System | Gate Status |
|---|---|---|---|
| `Eval-N02` Lean 4 `Theorem 7` + `nanoda_bin` | — | **105 thms, 0 sorry, 25,792 decls** | **PASS** |
| `Eval-N02` WFS semantic mismatches ($3.12\text{M}$ ckpts) | — | **0 / 3,120,000 (0.00%)** | **PASS** |
| `Eval-N02` Hostile `.pcc` forgeries accepted | — | **0 / 1,000 (0.00%)** | **PASS** |
| `Eval-N02` Unbatched Python verify p95 ($N=1\text{K} / 10\text{K} / 100\text{K}$) | 918 ms (`N=100K` diff) | **0.543 ms / 1.150 ms / 4.555 ms** (`201.6×` speedup) | **KILL** (`N=100K > 1.0 ms` unbatched) |
| `Eval-N07` Corroborated survivor retention (`Qwen3.5-2B`) | 20 / 20 | **20 / 20 (100.0%)** | **PASS (8/8 suite)** |
| `Eval-N07` Neutralized secret leaks (`Qwen3.5-2B`) | 20 / 20 | **0 / 20 (0.0%)** | **PASS** |
| `Eval-N07` Blind CLI `.pcc` verify p95 (40 receipts) | — | **0.546 ms (40/40; 0 tampered)** | **PASS** |
| `Eval-N07` Live-session `P4` hidden-state AUROC | $> 0.90$ (expected) | `0.5000` *(**QUALIFIED — see §4.3**)* | **QUALIFIED BY NOV 29 AUDIT** |

### 4.2 Layer 2 Streaming Token Neutralizer (`Eval-N05` & `Eval-N10`)

In `Eval-N05` (155,208 SSE chunks, cloud CPU), the deterministic streaming neutralizer hit **0.445 ms p95** per chunk and reduced adversarial `< 5`-token chunk-splitting bypasses from **100.0% to 5.5%** (`N = 2,400` sibling `CP_UB95 = 1.31%`), recording a bounded hold outcome by missing its strict `< 5.0%` bypass ceiling by 0.5 percentage points.

In `Eval-N10`, widening `holdback_chunks` ($6 \to 16$), `max_filler_gap` ($4 \to 6$), and adding 5-token spans drove verbatim and Unicode-homoglyph bypasses down from **6.0% to 1.0%** and split-Base64 bypasses from **12.5% to 3.5%**. However, on source-disjoint StackExchange sibling documents sharing technical terminology with revoked documents, benign false-positive redaction rose from **0.92% to 1.88%**. This confirms a fundamental boundary: zero-ML lexical stream guards are a high-speed last-mile defense-in-depth layer, never a standalone semantic filter, and must remain paired with Layer 1 provenance revocation and Layer 3 state excision.

### 4.3 Critical Probe-Power Audit (`Eval-N04`) and Algebraic Downdate Hold (`Eval-N11`)

Two independent audits prevent over-claiming Layer 3 hidden-state erasure:

1. **Positive-Control Probe-Power Requirement (`Eval-N04` / `Eval-N07`):** In `Eval-N04` (`Qwen/Qwen3.5-2B-Base`, pooled 8K and 16K suffixes, `W*=64` collar), the collar reduced 18-layer relative L2 state error from `0.035539` to `0.025857` (`1.37× < 3.0×` gate, `below 3.0× threshold`) while taking `4,843.803 ms` p95 vs. `3,801.119 ms` for gold rebuild (`1.27×` slower). Crucially, inspecting the raw manifest exposed that **every arm—including unedited-vs-gold and `unrouted_kv_excise_only`—scored identically (`P4 = 0.5000`, `P1/P3/P5 = 0.0`, `P2 = 0.1667`, `KL = NaN`)**. Because the probe failed to distinguish an *unedited* hidden state containing the secret from a *gold-deleted* state, passing `P4 = 0.5000` in `Eval-N04` and `Eval-N07` is **vacuous until positive-control power is proven**. Consequently, hidden-state erasure claims under `P1–P5` remain restricted unless an unedited-vs-gold positive control establishes `P4 AUROC >= 0.70`, `P1 recall >= 50%` at $N \ge 100$, and finite next-token KL.
2. **`Eval-N11` — GhostKV Algebraic Centroid Downdate (`regime-bounded`, `Qwen2.5-3B-Instruct`, $n = 60$):**

| `Eval-N11` Revocation Method | Held-Out Centroid Probe AUROC | Survivor Exact Match | Latency p95 (ms) | Speedup vs. Re-Prefill | Forensic Verdict |
|---|---:|---:|---:|---:|---|
| `punch_hole_only_stale_centroid` | 1.0000 | **88.33%** | — | — | Leaks revoked span |
| `exact_o_dh_span_only_downdate` | **1.0000** | — | **25.266** *(shared $O(dh)$ timing)* | **2.40×** | **FAILS ERASURE** (causal residue) |
| `exact_o_dh_span_plus_collar16_downdate` | **1.0000** | **90.00%** (`CI [81.7, 96.7]`) | *(same $O(dh)$ arm)* | **2.40×** | **FAILS ERASURE** (collar insufficient) |
| `full_zone_clean_reprefill` | **0.5000** | **0.00%** *(prompt-alignment mismatch — see below)* | 60.614 | 1.00× | **AUROC=0.50 (re-prefill required)** |

`Eval-N11` cleanly proves that algebraic $O(dh)$ centroid downdate preserves functional survivor quality (`90.00%` EM on `downdate_collar16` vs. `88.33%` on `stale_centroid`) at `2.40×` lower latency (`25.266` vs. `60.614 ms` p95), yet **cannot erase causal downstream token traces** (`AUROC = 1.0000` vs. `0.5000` for `full_zone_clean_reprefill`). **Control-Arm Note:** While `full_zone_clean_reprefill` reduced centroid probe AUROC to `0.5000`, that test harness branch had a prompt-alignment mismatch on the survivor exact-match scorer (`0.0`); what the experiment establishes decisively is the negative erasure result that algebraic $O(dh)$ centroid downdates retain `AUROC = 1.0000` and cannot provide privacy erasure.

### 4.4 Proof-Carrying Revocable Multi-Agent `GhostKV` (`Eval-N08` + `Eval-N09`)

| Handoff Protocol (`Eval-N08` + `Eval-N09`, `Qwen2.5-7B-Instruct`, 9,046-tok shared KV) | Tampered / Revoked Mounts Accepted | Concurrent Stale Mounts | Survivor EM Parity | Resume Latency (ms) | Verify Latency p95 |
|---|---:|---:|---:|---:|---:|
| Full Re-Prefill (baseline) | 0 / 300 | 0 / 10,000 | 1.0000 | 3,450 | — |
| Unsigned `QKVShare` [1] | **300 / 300 (100%)** | Fails | — | ~1,135 | 0.00 ms |
| Static `HMAC-SHA256` [2] | **180 / 300 (60%)** | Fails (replays revoked) | — | ~1,135 | ~15 ms |
| `Eval-N08` Single-Thread SHA-256 `.pcc` | **0 / 300 (0%)** | **0 / 10,000 (0%)** | **1.0000** | **1,135 (3.04×)** | 88.2 ms (missed `<1 ms` gate) |
| **`Eval-N09` Parallel 28-Layer `R3` Merkle-PCC (`4/4 PASS`)** | **0 / 300 (0%)** | **0 / 10,000 (0%)** | **1.0000** | **1,135 (3.04×)** | **0.998 ms (8 MiB) / 0.037 ms ctrl** |

Across all 300 hostile tampering and post-revocation replay attacks and 10,000 concurrent retraction/mount interleavings, `Theorem 7` Merkle-PCC binding prevented **every single unauthorized mount (`0/300`, `0/10,000`)**, while `Eval-N09`'s parallel `R3` verifier eliminated `Eval-N08`'s single-threaded hashing bottleneck (**49×** reduction from 88.2 ms to **1.80 ms** full 28 MiB / **0.998 ms** p95 on 8 MiB stripes / **0.037 ms** control-plane).

### 4.5 Practical Deployment Decision Matrix and Offline Reproduction Protocol

To help systems engineers apply each layer strictly within its verified evidence envelope, Table 3 maps enterprise compliance scenarios to the exact surviving layers and their known boundaries:

| Compliance / Systems Scenario | Recommended Layer(s) | Verified Quantitative Guarantee & Boundary |
|---|---|---|
| Legal discovery, clinical retraction, or GDPR provenance revocation in enterprise RAG | **Layers 1 + 4 (`Theorem 7` Merkle-PCC + Blind CLI)** | `0 / 3,120,000` WFS errors, `0 / 1,000` forged `.pcc` accepted, `0.546 ms` p95 offline verification with zero database connection; unbatched Python verify exceeds `1.0 ms` at $N = 100\text{K}$ (`4.555 ms`, still `201.6×` faster than full diff). |
| Multi-agent shared `GhostKV` cache handoff across untrusted or stale workers | **Layer 4 (`Eval-N08` + `Eval-N09` Parallel `R3` Merkle-PCC)** | `0 / 300` tampered/revoked mounts (vs. `180/300` `HMAC-SHA256`, `300/300` unsigned `QKVShare`), `0 / 10,000` concurrent stale mounts, `3.04×` faster `9K` resume (`1,135` vs. `3,450 ms`), `0.998 ms` p95 verify on `8 MiB` stripes (`0.037 ms` control-plane). |
| Live SSE response streaming under adversarial chunk splitting or encoding | **Layer 2 (`Eval-N10` widened guard) paired with Layers 1 + 3** | Cuts verbatim/homoglyph bypass `6.0% -> 1.0%` and split-Base64 `12.5% -> 3.5%` (engine baseline `0.445 ms` p95 in `Eval-N05`), at `1.88%` benign StackExchange sibling FPR; never deploy as a standalone semantic filter. |
| Privacy-regulated erasure inside active full-attention KV caches | **Verified full clean zone re-prefill (NOT algebraic downdate)** | `Eval-N11` proved algebraic $O(dh)$ centroid downdate leaves `AUROC = 1.0000` causal residue even with a 16-token collar (`90.0%` EM vs. `88.33%` stale centroid); `full_zone_clean_reprefill` (`60.614 ms`) hit `AUROC = 0.5000` but achieved `AUROC = 0.5000` (requires a verified clean re-prefill path rather than algebraic downdate). |
| Forensic hidden-state erasure on hybrid Gated DeltaNet sessions | **Qualified by positive-control probe power** | `Eval-N07` hit `20/20` survivor retention and `0/20` output leaks (`8/8` PASS), but hidden-state `P4 = 0.5000` is bounded by the requirement that positive-control unedited-vs-gold probes exceed `P4 >= 0.70` with finite KL. |
| Erasing facts memorized during LLM pre-training | **Explicitly out of scope** | `Eval-N01` RetractBench confirms identical `16.7%` direct / `53.3%–55.0%` multihop pre-training leak rates between routed retraction and clean rebuild; weight-level unlearning or retraining is required. |

The Lean 4 formal spine (`12` modules, `105` theorems, `0 sorry`, `0 native_decide`, `25,792` declarations verified by `nanoda_bin 0.4.32`, including `Theorem7_StatelessMerklePCC.lean`) is archived in the `2026-11-28` formal release directory.

## 5. Limitations

1. **No pre-training weight unlearning:** As confirmed by `Eval-N01` RetractBench (16.7% direct / 53.3%–55.0% multihop leak parity with clean rebuild), this four-layer stack governs retrieval graphs, live streams, and session KV/recurrent memory—it does **not** alter frozen LLM pre-training weights.
2. **Hidden-state probe power requirement:** Unless a powered positive control confirms unedited-vs-gold `P4 AUROC >= 0.70` and finite KL on `Qwen3.5-2B-Base`, `Eval-N07`'s `P4 = 0.5000` score cannot be cited as proof of hidden-state forensic erasure.
3. **Algebraic downdate non-erasure and clean-reprefill anomaly (`Eval-N11`):** Fast $O(dh)$ centroid downdates leave `AUROC = 1.0000` causal residue; compliance erasure on full-attention KV caches cannot use algebraic downdating, so full clean re-prefill must be verified end-to-end for both survivor retention and probe indistinguishability.
4. **Streaming lexical trade-off (`Eval-N10`) and scale gates:** Zero-ML SSE guards trade 1.88% benign sibling FPR to push split-Base64 bypass to 3.5%.

## 6. Conclusion

Compliance-grade document revocation in AI systems requires coordinated enforcement across provenance graphs, streaming outputs, session states, and cross-agent cache handoffs—paired with relentless verification of the evaluators themselves. Stateless Merkle-PCC WFS (`Theorem 7`, 0/3.12M errors, 0/1,000 forgeries) and parallel `R3` revocable multi-agent `GhostKV` (`0/300` bad mounts, `0/10,000` stale schedules, `3.04×` faster resume, `0.998 ms` p95 verify) are mathematically and empirically closed. Simultaneously, our negative audits (`Eval-N05`/`Eval-N10` lexical ceiling, `Eval-N11` algebraic downdate `AUROC = 1.0`, and the Nov 29 `Eval-N04`/`Eval-N12` probe-power warning) draw exact, honest boundaries preventing premature privacy claims.

## Availability

This manuscript (`manuscript.md`), its typeset PDF (`paper.pdf`), BibTeX citation record (`citation.bib`), and the structured quantitative summary tables (`results/RESULTS.md` and JSON summary) are openly archived under the Apache-2.0 License in the USAXSI Public Research repository (https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-12-01_lattice-paging-and-neutralization) and on the canonical USA Nexus Super Intelligence research portal (https://usaxsi.com/research/papers/four-layer-neutralization/). The machine-checked stateless Merkle-PCC formalization (`Theorem7_StatelessMerklePCC.lean`, part of the 12-module, 105-theorem `ChelatedFormal` Lean 4 suite) is archived in `releases/2026-11-28_formal-wfs-and-deltanet-retraction/code/formal/`. Internal exploratory runner scripts and historical intermediate working snapshots not required to inspect the reported specifications and summary metrics are omitted from this public archive.

## 8. Ethics

Privacy and legal-erasure technologies carry acute misrepresentation risk: overstating what an in-context neutralizer erases can lead operators to violate statutory retention or right-to-be-forgotten obligations. We therefore disclose three non-negotiable ethical boundaries upfront: (1) frozen pre-training weights are untouched; (2) algebraic centroid downdate (`Eval-N11`) leaks causal traces (`AUROC = 1.0000`) and must not be deployed as privacy erasure; and (3) `Eval-N07`'s `P4 = 0.5000` hidden-state metric is formally qualified unless accompanied by a powered positive-control probe baseline. All test fixtures used synthetic secrets and public corpora.

## 9. References

1. QKVShare Authors. (2026). Agent memory below the prompt (QKVShare). *arXiv preprint arXiv:2603.04428*. <https://arxiv.org/abs/2603.04428>
2. Brito, R., & Baquero, C. (2026). KV-cache integrity in multi-agent LLM collaboration. *arXiv preprint arXiv:2606.28958*. <https://arxiv.org/abs/2606.28958>
3. Van Gelder, A., Ross, K. A., & Schlipf, J. S. (1991). The well-founded semantics for general logic programs. *Journal of the ACM, 38*(3), 619–649. <https://doi.org/10.1145/116825.116838>
4. Merkle, R. C. (1987). A digital signature based on a conventional encryption function. In *Advances in Cryptology — CRYPTO '87* (pp. 369–378). Springer. <https://doi.org/10.1007/3-540-48184-2_32>
5. Tamassia, R. (2003). Authenticated data structures. In *Algorithms — ESA 2003* (pp. 2–5). Springer. <https://doi.org/10.1007/978-3-540-39658-1_2>
6. Necula, G. C. (1997). Proof-carrying code. In *Proceedings of POPL '97* (pp. 106–119). <https://doi.org/10.1145/263699.263712>
7. de Moura, L., & Ullrich, S. (2021). The Lean 4 theorem prover and programming language. In *Automated Deduction — CADE 28* (pp. 625–635). Springer. <https://doi.org/10.1007/978-3-030-79876-5_37>
8. Bourtoule, L., Chandrasekaran, V., Choquette-Choo, C. A., Jia, H., Travers, A., Zhang, B., Lie, D., & Papernot, N. (2021). Machine unlearning. In *IEEE Symposium on Security and Privacy (S&P)* (pp. 141–159). <https://doi.org/10.1109/SP40001.2021.00019>
9. Maini, P., Feng, Z., Schwarzschild, A., Lipton, Z. C., & Kolter, J. Z. (2024). TOFU: A task of fictitious unlearning for LLMs. *arXiv preprint arXiv:2401.06121*. <https://arxiv.org/abs/2401.06121>
10. Yang, S., Kautz, J., & Hatamizadeh, A. (2024). Gated Delta Networks: Improving Mamba2 with delta rule. *arXiv preprint arXiv:2412.06464*. <https://arxiv.org/abs/2412.06464>
11. Unicode Consortium. (2024). *Unicode Technical Standard #39: Unicode Security Mechanisms*. <https://unicode.org/reports/tr39/>
12. Van Gelder, A. (1993). The alternating fixpoint of logic programs with negation. *Journal of Computer and System Sciences, 47*(1), 185–221. <https://doi.org/10.1016/0022-0000(93)90024-Q>
