# Matched Controls for Editable Memory, Intent-First Versioned Admission, Lean-Verified Attention KL, and Ramanujan–Leech Equal-Byte Lattice Decoding

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-12-01 (`Cohort 2026-12-01`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-12-01_lattice-paging-and-neutralization`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/editable-memory-controls-and-leech-shells/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research

## Abstract

Externalized count tables, continual model-editing overlays, and high-dimensional lattice KV codecs have recently attracted renewed interest through two external releases—`WTable-LM` (pretraining count tables plus a final-hidden-state WikiBigEdit continual editor) [1] and Axiom Math's Lean formalization of Deligne's Ramanujan–Petersson bound [2]—and because external-memory and lattice claims frequently conflate dictionary access, byte budgets, and evaluation masks, we executed a matched-control empirical and formal audit spanning four tightly linked studies:

1. **Count-Table Complexity and WikiBigEdit Lexical Control:** Rebuilding `WTable-LM`'s exact filter, seeded shuffle, 10,000-write / 9,999-key stream, and final 1,000-fact WikiBigEdit [5] sample on CPU, a pure verbatim-subject + character-trigram Jaccard lexical control scored **999/1,000** original updates, **976/1,000** rephrases (vs. 974 published hidden overlay), and **931/1,000** persona prompts (vs. 899 published overlay)—and **9,966 / 9,736 / 9,222** across all 10,000 writes—with 17/1,000 locality exposures. On matched 1,656,352-byte count tables compiled from 3,997,745 tokens for frozen `Qwen2.5-0.5B-Instruct` ($\alpha = 0.05$, discount 0.25), full contiguous backoff achieved the lowest held-out NLL (**2.51357 nats** on 64 fresh articles / 14,336 tokens; **2.48461 nats** on 60 official WikiText-103 [12] articles / 13,440 tokens), while adding sparse skip channels to identical reduced-contiguous entries yielded `+0.00083 [-0.00185, +0.00327]` and `+0.00034 [-0.00150, +0.00212]` nats—leaving sparse-channel gain unresolved. On 40 held-out subjects with matched Wikidata ID dictionaries, lexical lookup matched or beat the hidden-state gate (**40/40 vs. 22/40** ID aliases; **33/40 vs. 19/40** personas) at **14.8× smaller index size** (`31,070 B` vs. `461,150 B`) and **1,092× lower CPU latency** (`0.262 ms` vs. `286.107 ms`), triggering **`regime-bounded`** on the hidden editor.
2. **Intent-First Versioned Admission and Open-Set Final-Output Denial (`HOLD`):** Across 131 fresh WikiBigEdit subjects (13,180 arm decisions), ranking pre-update routing records *before* checking version admission (`intent_then_admit`) cut wrong-relation emissions after revocation by **96.95 percentage points (`[95.42, 98.28]`)** relative to `admit_then_rank` (`16/524` vs. `524/524`, `0/131` literal and two-hop fallthroughs, `131/131` version-guard rejections on late revokes), yet emitted wrong live siblings on 4/131 revoked rephrases, 12/131 revoked personas, and 57/57 unwritten relations at 1.91×–2.79× read-image retention cost (zero denied payloads, retained route metadata)—failing its registered gates (**`HOLD`**). On 611 fresh fourth-period subjects, score-margin gating answered **365 vs. 305** intact rephrases correctly yet still leaked 2 wrong siblings (**`HOLD`**); a post hoc final-output policy that declines high-margin denied records yielded **48/64** explicit abstentions at **0/144** unwanted refusals (vs. `64/64` and `50/144` when declining all store misses).
3. **Lean 4.36.0-rc1 [10] Causal Attention-KL Identity and Taylor Remainder Proof:** In `code/AttentionKL.lean` (kernel-checked using only `propext`, `Classical.choice`, `Quot.sound`), we prove the exact exponential-tilt identity $\mathrm{KL}(p \| \hat{p}) = \log \sum_{j \in S} p_j e^{e_j} - \sum_{j \in S} p_j e_j$ over causal prefixes $S = \{0, \dots, t\}$, derive the exact cubic Taylor remainder bound $|\mathrm{KL}(p \| \hat{p}) - \frac{1}{2}\operatorname{Var}_p(e)| \le (\max e - \min e)^3 / 6$, verify 80-digit `Decimal` vs. binary64 parity to $1.78 \times 10^{-15}$ nats across 141 rows, and prove how legacy histogram bin upper edges manufacture a spurious `0.01`-nat median when $\ge 50\%$ of `F4k` slacks equal zero.
4. **Ramanujan–Petersson / Golay–Leech Exact Shell Audit ($n = 0 \dots 32$) and Equal-Byte Real-Key Lattice Decoding (Primary + 4-Cell Follow-Up):** Exploiting $\Theta_{E_8^3}(q) - \Theta_{\Lambda_{24}}(q) = 720\,\Delta(q)$, we independently enumerated extended-Golay Leech coordinates and expanded $E_4^3 - 720\Delta$, verifying **$r_{E_8^3}(n) - r_{\Lambda_{24}}(n) = 720\,\tau(n)$ with zero residual at every $n \in \{0, \dots, 32\}$** (e.g., $n=2$: $179,280 - 196,560 = -17,280 = 720 \cdot (-24)$). Evaluating **exact equal-serialized-byte** wire streams (`1,126,972 B` = `4.299057 bpd`, zero repairs, zero escapes) **passed the preregistered `< 0.97` attention-KL gate on both models in BOTH cohorts**: in the **primary evaluation cohort** (layers 9 & 21, KV head 0, 20 streams), Leech/$E_8^3$ mean KL ratio was **`0.900 [0.872, 0.929]`** on `Qwen2.5-7B-Instruct` (**−10.0%**) and **`0.867 [0.816, 0.916]`** on `Llama-3.1-8B-Instruct` (**−13.3%**); in the **4-cell follow-up cohort** (layers 5 & 17 × KV heads 1 & 3, 16 held-out docs, `4.16e-17` scorer parity), Leech/$E_8^3$ ratio was **`0.9166 [0.8849, 0.9576]`** on `Qwen2.5-7B-Instruct` (**−8.34%**) and **`0.9024 [0.8696, 0.9361]`** on `Llama-3.1-8B-Instruct` (**−9.76%**). Simultaneously, we report the honest systems boundary: repacking 4 cells saves only **1.31%** (Qwen) / **0.57%** (Llama) of total K+V bytes, BoolQ [11] scores are identical (`10/12` Qwen, `11/12` Llama), and unoptimized CPU per-token restoration runs at **0.547 / 0.543 tok/s** vs. **19.35 / 17.62 tok/s** dense.

**Keywords:** WTable-LM lexical control; WikiBigEdit; versioned fact admission; intent-first routing; Lean 4 attention KL; Ramanujan tau function; Leech lattice; Golay code; equal-byte KV wire format

## 1. Introduction

High-leverage systems research requires testing external breakthroughs and internal hypotheses under **identical resource budgets, candidate sets, and evaluation definitions**. Two external late-2026 releases directly intersected USA Nexus Super Intelligence (XSI)'s memory and lattice research tracks:

- **Editable external memory (`WTable-LM` [1]):** Combined a 103M-parameter model with a 7.96 GiB corpus-compiled sparse table bank and a separate inference-time continual editor using final hidden states (`cosine > 0.93`) plus verbatim 64-token subject spans to achieve 99.9% original / 97.4% rephrase / 89.9% persona exact match on a 1,000-fact WikiBigEdit sample. Two controlled questions immediately arise: (i) How much of the table pretraining gain comes from sparse skip channels versus ordinary contiguous n-gram backoff at equal bytes? (ii) How much of the continual-editor score comes from final-hidden-state geometry versus verbatim subject matching and trigram similarity—and what happens when stored facts are **revoked** or depend on two-hop premises?
- **Modular-form lattice shell counts and formal proofs (Axiom Math [2]):** Formalized Deligne's theorem $|\tau(p)| \le 2p^{11/2}$ in Lean 4 using a challenge/comparator harness restricting axioms to `propext`, `Classical.choice`, and `Quot.sound`. In 24-dimensional KV-cache lattice quantization (`E8³` vs. Leech lattice $\Lambda_{24}$), Deligne's theorem enters via the exact theta-series identity $\Theta_{E_8^3}(q) - \Theta_{\Lambda_{24}}(q) = 720\,\Delta(q)$, directly governing exact finite-ball codebook shell capacities—and raising two concrete tests: (i) Does our extended-Golay Leech coordinate construction match the exact modular-form counts across $n = 0 \dots 32$? (ii) Does $\Lambda_{24}$ beat $E_8^3$ on real LLM causal attention KL when **every single framing, calibration, sink, overload, and tail byte is matched identically on the wire**, and what is its actual end-to-end runtime cost?

This paper reports four matched-control empirical and formal studies across external count tables, versioned admission, Lean 4 causal attention KL, and 24D Leech versus $E_8^3$ lattice decoding, reporting every verified gain and negative boundary without omission.

## 2. Related Work

### 2.1 Non-parametric count tables and continual model editing

Classical interpolated Kneser–Ney n-gram language models [3] and retrieval-augmented LM interpolation (`kNN-LM` [4]) improve perplexity by mixing corpus statistics with neural output distributions. Continual knowledge editing methods (`ROME`, `MEMIT`, `GRACE`, `SERAC`, `WikiBigEdit` [5]) either modify model weights or route edits through an external memory scope classifier. `WTable-LM` [1] proposed both corpus-compiled sparse table banks and a hidden-state logit-bias overlay (hidden-state logit overlay). Our matched controls isolate contiguous vs. skip-channel table bytes, lexical vs. hidden-state gating at matched candidate dictionaries, and store-level revocation semantics (`intent_then_admit` vs. `admit_then_rank` vs. tombstones).

### 2.2 Modular forms, 24D unimodular lattices, and formal verification

Conway and Sloane [6] established that the 24-dimensional Leech lattice $\Lambda_{24}$ achieves the densest sphere packing in $\mathbb{R}^{24}$ (proven optimal by Cohn et al. [7]) and possesses no vectors of squared norm 2, while $E_8^3$ contains $3 \times 240 = 720$ roots of norm 2. Both are even unimodular lattices of rank 24, so their theta series are weight-12 modular forms for $\mathrm{SL}_2(\mathbb{Z})$ spanned by the Eisenstein series $E_4^3$ and Ramanujan's cusp form $\Delta(q) = \sum_{n \ge 1} \tau(n) q^n$ [8]. Deligne [9] proved Ramanujan's conjecture $|\tau(p)| \le 2p^{11/2}$ via Weil's conjectures; Axiom Math [2] formalized a Lean 4 proof under a standalone challenge comparator. We apply both the classical theta identity (for exact finite-ball rate accounting) and the Lean challenge-comparator discipline (for causal attention KL in `AttentionKL.lean`).

## 3. Mathematical Proofs and Exact Formulations

### 3.1 Exact Causal Attention-KL Identity and Cubic Taylor Remainder (`AttentionKL.lean`)

Let $S = \{0, \dots, t\}$ be the inclusive causal prefix of a query at position $t$, let $z, \hat{z} \in \mathbb{R}^{|S|}$ denote exact and quantized key logits with error vector $e_j = \hat{z}_j - z_j$, and define $p = \operatorname{softmax}_S(z)$, $\hat{p} = \operatorname{softmax}_S(\hat{z})$, $Z = \sum_{j \in S} e^{z_j}$, and $\hat{Z} = \sum_{j \in S} e^{\hat{z}_j}$.

**Theorem 1 (Exact Exponential-Tilt KL Identity — Kernel-Checked in Lean 4.36.0-rc1 [10]).** *For any finite nonempty support $S$ and real logit vectors $z, \hat{z}$:*

$$
\mathrm{KL}(p \,\|\, \hat{p}) \;=\; \sum_{j \in S} p_j \log \frac{p_j}{\hat{p}_j} \;=\; \log\!\left(\sum_{j \in S} p_j \exp(e_j)\right) - \sum_{j \in S} p_j e_j.
$$

*Proof.* Observe that $\sum_{j \in S} p_j \exp(e_j) = \sum_{j \in S} \frac{e^{z_j}}{Z} e^{\hat{z}_j - z_j} = \frac{1}{Z} \sum_{j \in S} e^{\hat{z}_j} = \frac{\hat{Z}}{Z}$. For every $j \in S$, $\log(p_j / \hat{p}_j) = (z_j - \log Z) - (\hat{z}_j - \log \hat{Z}) = \log(\hat{Z}/Z) - e_j$. Taking the expectation under $p$ yields $\mathrm{KL}(p \| \hat{p}) = \log(\hat{Z}/Z) - \sum_{j \in S} p_j e_j = \log(\sum_{j \in S} p_j e^{e_j}) - \sum_{j \in S} p_j e_j$. In particular, a constant shift $e_j = c$ adds $c$ to both terms and yields $\mathrm{KL} = 0$ identically. Formalized and kernel-checked in `code/AttentionKL.lean` using exclusively `propext`, `Classical.choice`, and `Quot.sound`. $\square$

**Proposition 2 (Exact Cubic Taylor Remainder Bound).** *Let $\Delta_e = \max_{j \in S} e_j - \min_{j \in S} e_j$ be the visible logit-error range. Then:*

$$
\left|\,\mathrm{KL}(p \,\|\, \hat{p}) - \tfrac{1}{2} \operatorname{Var}_p(e)\,\right| \;\le\; \frac{\Delta_e^3}{6}.
$$

*Proof.* Define the cumulant generating function $g(u) = \log \mathbb{E}_p[\exp(u e)]$ on $u \in [0, 1]$, so $\mathrm{KL}(p \| \hat{p}) = g(1) - g'(0)$. Direct differentiation gives $g(0) = 0$, $g'(0) = \mathbb{E}_p[e]$, $g''(0) = \operatorname{Var}_p(e)$, and $g'''(s) = \mathbb{E}_{p^{(s)}}[(e - \mathbb{E}_{p^{(s)}}[e])^3]$, where $p^{(s)}_j \propto p_j \exp(s e_j)$ is the tilted distribution at $s \in [0, 1]$. For every $j \in S$, $|e_j - \mathbb{E}_{p^{(s)}}[e]| \le \Delta_e$, so $|g'''(s)| \le \Delta_e^3$. Applying Taylor's theorem with Lagrange remainder at $u = 1$ gives $|g(1) - g'(0) - \frac{1}{2}g''(0)| = \frac{1}{6}|g'''(\xi)| \le \Delta_e^3 / 6$. $\square$

**Corollary 3 (`F4k` Envelope Slack and Histogram Artifact).** *Write $dz_j = z_j - \hat{z}_j = -e_j$. The `L5` absolute upper logit $\hat{z}_j + |dz_j|$ exceeds $z_j$ by $|dz_j| - dz_j = 2 \max(0, -dz_j)$, which equals $0$ whenever $dz_j \ge 0$ and $2|dz_j|$ whenever $dz_j < 0$. Consequently, whenever $\ge 50\%$ of candidates have $dz_j \ge 0$, a histogram reporting bin upper edges with first bin $[0, 0.01]$ outputs a spurious median of `0.01` nats even when the median absolute error $|dz_j|$ is large (`0.375` nats in our frozen fixture).*

### 3.2 Exact Modular-Form Identity Relating $E_8^3$ and Leech $\Lambda_{24}$ Shell Counts

Let $r_L(n) = |\{v \in L : \|v\|_2^2 = 2n\}|$ be the number of lattice points of squared norm $2n$ in an even unimodular lattice $L \subset \mathbb{R}^{24}$, with theta series $\Theta_L(q) = \sum_{n=0}^{\infty} r_L(n) q^n$. The space $M_{12}(\mathrm{SL}_2(\mathbb{Z}))$ of weight-12 modular forms has dimension 2, spanned by $E_4(q)^3 = \bigl(1 + 240 \sum_{m \ge 1} \sigma_3(m) q^m\bigr)^3$ and $\Delta(q) = q \prod_{m \ge 1} (1 - q^m)^{24} = \sum_{n \ge 1} \tau(n) q^n$.

**Theorem 2 (Exact 24D Codebook Shell-Difference Identity).** *Because $\Theta_{E_8}(q) = E_4(q)$ and $\Lambda_{24}$ has $r_{\Lambda_{24}}(0) = 1$ and $r_{\Lambda_{24}}(1) = 0$ (no norm-2 roots) while $r_{E_8^3}(1) = 720$:*

$$
\Theta_{E_8^3}(q) \;=\; E_4(q)^3, \qquad \Theta_{\Lambda_{24}}(q) \;=\; E_4(q)^3 - 720\,\Delta(q), \qquad r_{E_8^3}(n) - r_{\Lambda_{24}}(n) \;=\; 720\,\tau(n) \quad \forall n \ge 0.
$$

*At every prime $p$, Deligne's theorem implies $|r_{E_8^3}(p) - r_{\Lambda_{24}}(p)| \le 1440\,p^{11/2}$, while the exact identity supplies exact integer inclusive-ball capacities $N_L(R) = \sum_{n=0}^{R} r_L(n)$ for both prime and composite indices—enabling exact fixed-bit-width ranking (`94-bit` inclusive-ball index + `2` overload bits = `96 bits` per 24D block) with zero rate mismatch.*

We independently verified this identity in `code/verify_ramanujan_leech_shells.py` by counting allowed coordinates modulo 8 across all extended binary Golay $\mathcal{G}_{24}$ codewords (weight enumerator $1 + 759 y^8 + 2576 y^{12} + 759 y^{16} + y^{24}$) and comparing against $E_4^3$ and $\Delta$ across all $n \in \{0, 1, \dots, 32\}$:

| $n$ ($\|v\|^2 = 2n$) | $r_{\Lambda_{24}}(n)$ (Golay Enumeration) | $r_{E_8^3}(n)$ ($E_4^3$) | Ramanujan $\tau(n)$ | Residual $(r_{E_8^3} - r_{\Lambda_{24}}) - 720\tau(n)$ |
|---:|---:|---:|---:|---:|
| 0 | 1 | 1 | 0 | **0** |
| 1 | 0 | 720 | 1 | **0** |
| 2 | 196,560 | 179,280 | −24 | **0** |
| 3 | 16,773,120 | 16,954,560 | 252 | **0** |
| 4 | 398,034,000 | 396,974,160 | −1,472 | **0** |
| 5 | 4,629,381,120 | 4,632,858,720 | 4,830 | **0** |
| 32 | 3,417,887,115,322,439,760 | 3,417,886,973,693,900,880 | −196,706,304 | **0** |

Every single row from $n = 0$ through $n = 32$ matched with **exact integer residual 0**.

## 4. Empirical Results: Wins, Holds, and Audited Failures

### 4.1 WTable-LM Count Tables and WikiBigEdit Lexical Control

**Table 1 — WikiBigEdit Fresh Lexical Control vs. Published Hidden-State Overlay (SHA-256 verified):**

| Prompt Type | Published `WTable` Hidden Overlay (exact / 1,000) | Pure CPU Lexical Control (exact / same 1,000) | Pure CPU Lexical Control (exact / all 10,000) |
|---|---:|---:|---:|
| Original update | 999 | **999** (801 unique subject match) | 9,966 |
| Rephrase | 974 | **976** | 9,736 |
| Persona | 899 | **931** | 9,222 |
| Locality exposure (overrides triggered) | 98.2% prior preserved | 17 / 1,000 matched | 128 / 10,000 matched |

**Table 2 — Matched 1,656,352-Byte Count-Table Confirmation (`Qwen2.5-0.5B-Instruct`, $\alpha = 0.05$, discount 0.25, NLL in nats):**

| Confirmation Cohort | Bare LM | Unigram | Shuffled Counts | **Full Contiguous** | Reduced Contiguous | Reduced + Skip | Skip − Reduced [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64 fresh articles (14,336 tokens) | 2.58218 | 2.57201 | 2.52998 | **2.51357** | 2.51744 | 2.51827 | `+0.00083 [-0.00185, +0.00327]` |
| 60 official test articles (13,440 tokens) | 2.55412 | 2.54511 | 2.50373 | **2.48461** | 2.48927 | 2.48962 | `+0.00034 [-0.00150, +0.00212]` |

An exact-text overlap screen flagged **0/64** fresh and **0/60** official windows (longest match 36 and 30 tokens). On 40 held-out repeated-subject WikiBigEdit entities with matched Wikidata ID dictionaries, lexical ranking tied hidden-state gating on literals (`40/40` vs. `40/40`) and beat it decisively on ID aliases (`40/40` vs. `22/40`) and personas (`33/40` vs. `19/40`) while using **31,070 B** vs. **461,150 B** (14.8× smaller) and **0.262 ms** vs. **286.107 ms** median CPU latency (**1,092× faster**), resulting in **`regime-bounded`** for the hidden editor.

### 4.2 Intent-First Versioned Admission & Open-Set Final-Output Denial

**Table 3 — Fresh 131-Subject Store-Boundary Revocation Study (Wrong-Relation / Stale-Version Emissions; Expect 0 / 0):**

| Query Stratum (Fresh Cohort) | Keyed | Tombstone | Admit-then-Rank | **Intent-then-Admit** | Relation-ID Oracle |
|---|---:|---:|---:|---:|---:|
| Literal revoke ($n = 131$) | 0 / 131 | 131 / 0 | 131 / 0 | **0 / 0** | 0 / 0 |
| Rephrased revoke ($n = 131$) | 4 / 127 | 131 / 0 | 131 / 0 | **4 / 0** | 0 / 0 |
| Persona revoke ($n = 131$) | 12 / 119 | 131 / 0 | 131 / 0 | **12 / 0** | 0 / 0 |
| Two-hop revoke ($n = 131$) | 0 / 131 | 0 / 131 | 131 / 0 | **0 / 0** | 0 / 0 |
| Unwritten relation ($n = 57$) | 57 / 0 | 57 / 0 | 57 / 0 | **57 / 0** | 0 / 0 |

Across the four revoke strata (`524` queries), `intent_then_admit` reduced wrong-relation emissions by **96.95 percentage points (`[95.42, 98.28]`)** over `admit_then_rank` (`16/524` vs. `524/524`) and rejected **131/131** instances on all four late-event probes (revoked correction head, direct revoke after pin, correction after pin, parent revoke after pin), while retaining 0 denied payloads at **1.91×** (`80,375` vs. `41,977 B`) to **2.79×** (`117,210` vs. `41,977 B`) logical read-image byte cost. Because 16/524 revoked paraphrases/personas and 57/57 unwritten relations still fell through, the registered verdict is **`HOLD`**.

On **611 fresh fourth-period subjects** (open-set and final-denial evaluation), score-margin gating answered **365 vs. 305** intact rephrases correctly (same 19/393 calibration false accepts), yet 2 revoked rephrases still emitted a wrong live sibling (**`HOLD`**). Crucially, on the prespecified 16-subject model-fallback subset (`64` revokes, `144` gold-eligible):
- **Ordinary Qwen fallback:** `0/64` explicit abstentions, `0/144` unwanted refusals, `94/144` exact gold (62/64 denied strings emitted by keyed store).
- **Decline selected denied record (margin-gated):** **`48/64` explicit abstentions, `0/144` unwanted refusals, `94/144` exact gold** (66 vs. 114 fallback calls).
- **Decline every store miss:** `64/64` explicit abstentions, **`50/144` unwanted refusals**, `94/144` exact gold.

### 4.3 Lean 4.36.0-rc1 KL Verification and Equal-Byte Leech vs. $E_8^3$ Decoding

In the exact binary64 KL reference evaluator, binary64 shifted log-sum-exp agreed with 80-digit `Decimal` to **$1.78 \times 10^{-15}$ nats** across all 141 rows (vs. $10^{-9}$ tolerance); negative controls verified that leaking future keys jumps KL from `0.935795` to `38.000000` nats, reversing KL gives `1.266604`, and `F4k`'s histogram reports `0.01` nats against an actual `0.375`-nat median absolute error.

**Table 4a — Primary Equal-Serialized-Byte (`1,126,972 B` = `4.299057 bpd`, 652,800 Verified Frames) Attention-KL Gate (Layers 9 & 21, KV Head 0, 20 Streams, 16 Held-Out 1,024-Tok Docs):**

| Model (Primary Preregistered Cohort) | Scalar Mean KL | $E_8^3$ KL | **Leech $\Lambda_{24}$ KL** | **Leech / $E_8^3$ [Paired 95% CI]** | Gate (`CI_hi < 0.97`) |
|---|---:|---:|---:|---:|:---:|
| **`Qwen2.5-7B-Instruct`** | 0.052715 | 0.022612 | **0.020349** | **`0.900 [0.872, 0.929]`** (−10.0%) | **PASS** |
| **`Llama-3.1-8B-Instruct`** | 0.030839 | 0.019920 | **0.017277** | **`0.867 [0.816, 0.916]`** (−13.3%) | **PASS** |

At `1.995628` measured bits/dimension, the separate water-filled codec also favored Leech (`0.924` on Qwen, `0.948` on Llama).

**Table 4b — Follow-Up 4-Cell Equal-Serialized-Byte (`1,126,972 B` = `4.299057 bpd`) Attention-KL Replication (Layers 5 & 17 × KV Heads 1 & 3, 16 Held-Out Docs, Zero Repairs, `4.16e-17` Scorer Parity):**

| Model (4-Cell Follow-Up × 16 Docs = 24 Streams) | Dense KL | Scalar KL | $E_8^3$ KL | **Leech $\Lambda_{24}$ KL** | **Leech / $E_8^3$ [Paired 95% CI]** | Gate (`CI_hi < 0.97`) | Ideal Whole-Cache K+V Saving |
|---|---:|---:|---:|---:|---:|:---:|---:|
| **`Qwen2.5-7B-Instruct`** | 0 | 0.028027 | 0.014933 | **0.013687** | **`0.9166 [0.8849, 0.9576]`** (−8.34%) | **PASS** | 1.31% (0.88% per-doc) |
| **`Llama-3.1-8B-Instruct`** | 0 | 0.053777 | 0.015335 | **0.013838** | **`0.9024 [0.8696, 0.9361]`** (−9.76%) | **PASS** | 0.57% (0.39% per-doc) |

Every single follow-up cell (8/8) favored Leech over $E_8^3$ (Qwen `0.8891–0.9539`; Llama `0.8535–0.9852`) and crushed scalar (`0.1886–0.6567`).

**Table 5 — Honest 24 GB Ampere GPU End-to-End Runtime & Downstream Quality (4 Simultaneous Patched Cells, CPU Unpack Charged):**

| Endpoint (end-to-end runtime audit) | Qwen Dense | Qwen Scalar | Qwen $E_8^3$ | Qwen Leech | Llama Dense | Llama Scalar | Llama $E_8^3$ | Llama Leech |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BoolQ [11] 1-token accuracy (12 questions) | 10/12 | 10/12 | 10/12 | **10/12** | 11/12 | 11/12 | 11/12 | **11/12** |
| Natural 8-tok dense exact agreement (16 docs) | 16/16 | 16/16 | 16/16 | **16/16** | 16/16 | 15/16 | 15/16 | **16/16** |
| Whole request, restore once (median s) | 0.829 | 0.775 | 5.364 | **2.862** | 0.834 | 0.824 | 4.286 | **2.783** |
| Decode window, restore every token (tok/s) | 19.35 | 16.24 | 0.270 | **0.547** | 17.62 | 13.15 | 0.257 | **0.543** |

While Leech beat $E_8^3$ by roughly 2× in CPU restore speed and matched dense free continuations on **16/16** Qwen and **16/16** Llama documents (vs. 15/16 for $E_8^3$ and scalar on Llama), charging CPU restoration makes both lattices **approximately 32–35× slower** than native BF16 per-token decode (`0.54 tok/s` vs. `17.6–19.4 tok/s`), proving that GPU-resident decoding is mandatory before Leech can deliver net wall-clock serving wins.

## 5. Limitations

1. **Whole-cache vs. 4-cell byte savings:** Patching 4 key cells reduces total BF16 K+V bytes by only 1.31% (Qwen) and 0.57% (Llama); full-model Leech KV deployment requires GPU-native Golay/Leech kernels to replace `0.54 tok/s` CPU restoration.
2. **Store emission vs. privacy erasure:** Retaining denied-head routing metadata in `intent_then_admit` blocks stale answer payloads (0 denied payloads stored) but retains question/relation metadata (`1.91×–2.79×` read image) and provides emission denial, **not** cryptographic erasure.
3. **Small downstream cohorts & frozen pretraining exposure:** BoolQ [11] ($n=12$) and 8-token continuation ($n=16$) cohorts carried no registered equivalence margin, and base-model pretraining exposure to WikiText-103 [12] / WikiBigEdit [5] remains unknown.

## 6. Conclusion

Matched controls strip away illusions rapidly. On external editable memory, a cheap CPU lexical control (`31 KiB`, `0.26 ms`) matches or outperforms `WTable-LM`'s hidden-state overlay (`461 KiB`, `286 ms`, `regime-bounded`), full contiguous backoff beats sparse skip channels at equal bytes, and `intent_then_admit` slashes post-revocation wrong-relation leaks by **96.95 pp** while still holding on open-set/unwritten queries. On 24D lattice quantization, the exact modular-form identity $r_{E_8^3}(n) - r_{\Lambda_{24}}(n) = 720\tau(n)$ (verified identically for $n = 0 \dots 32$), Lean 4.36.0-rc1 causal KL verification, and exact equal-byte streams (`4.299 bpd`) prove that **Leech $\Lambda_{24}$ beats $E_8^3$ in causal attention KL across both the primary preregistered cohort (−10.0% Qwen, −13.3% Llama) and the 4-cell follow-up (−8.34% Qwen, −9.76% Llama)**, while transparently bounding its current CPU restoration bottleneck (`0.54 tok/s`) until GPU-native Leech decoding kernels replace host-side restoration.

## Availability

This manuscript (`manuscript.md`), its typeset PDF (`paper.pdf`), BibTeX citation record (`citation.bib`), and the structured quantitative summary tables (`results/RESULTS.md` and JSON summary) are openly archived under the Apache-2.0 License in the USAXSI Public Research repository (https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-12-01_lattice-paging-and-neutralization) and on the canonical USA Nexus Super Intelligence research portal (https://usaxsi.com/research/papers/editable-memory-controls-and-leech-shells/). Accompanying formal and exact-enumeration artifacts (`code/AttentionKL.lean` and `code/verify_ramanujan_leech_shells.py`) are archived in `2026-12-01_lattice-paging-and-neutralization/code/`. Internal exploratory runner scripts and historical intermediate working snapshots not required to inspect the reported specifications and summary metrics are omitted from this public archive.

## 8. Ethics

All evaluations used pinned public datasets (`WikiBigEdit`, `WikiText-103`, `BoolQ`) and public open-weight models (`Qwen2.5`, `Llama-3.1`) with explicit SHA-256 input verification. Our `intent_then_admit` audit explicitly warns that retaining denied-head routing metadata can leak context via side-channel inference and must not be represented as privacy erasure.

## 9. References

1. Kim, Y. (2026). WTable-LM: Weights as code via corpus-compiled sparse table banks and continual editing overlays. *Preprints.org*, 202611.3172.v1. <https://doi.org/10.20944/preprints202611.3172.v1>
2. Axiom Math. (2026). Formalizing the Ramanujan–Petersson conjecture in Lean 4. <https://axiommath.ai/research/ramanujan-tau-function/>
3. Kneser, R., & Ney, H. (1995). Improved backing-off for m-gram language modeling. In *Proceedings of ICASSP '95* (Vol. 1, pp. 181–184). <https://doi.org/10.1109/ICASSP.1995.479394>
4. Khandelwal, U., Levy, O., Jurafsky, D., Zettlemoyer, L., & Lewis, M. (2020). Generalization through memorization: Nearest neighbor language models. In *Proceedings of ICLR 2020*. <https://arxiv.org/abs/1911.00172>
5. Thede, L., Roth, K., Bethge, M., Akata, Z., & Hartvigsen, T. (2025). WikiBigEdit: Understanding the limits of lifelong knowledge editing in LLMs. *arXiv preprint arXiv:2503.05683*. <https://arxiv.org/abs/2503.05683>
6. Conway, J. H., & Sloane, N. J. A. (1999). *Sphere Packings, Lattices and Groups* (3rd ed.). Springer-Verlag. <https://doi.org/10.1007/978-1-4757-6568-7>
7. Cohn, H., Kumar, A., Miller, S. D., Radchenko, D., & Viazovska, M. (2017). The sphere packing problem in dimension 24. *Annals of Mathematics, 185*(3), 1017–1033. <https://doi.org/10.4007/annals.2017.185.3.8>
8. Serre, J.-P. (1973). *A Course in Arithmetic*. Graduate Texts in Mathematics (Vol. 7). Springer-Verlag. <https://doi.org/10.1007/978-1-4684-9884-4>
9. Deligne, P. (1974). La conjecture de Weil. I. *Publications Mathématiques de l'IHÉS, 43*, 273–307. <https://doi.org/10.1007/BF02684373>
10. de Moura, L., & Ullrich, S. (2021). The Lean 4 theorem prover and programming language. In *Automated Deduction — CADE 28* (pp. 625–635). <https://doi.org/10.1007/978-3-030-79876-5_37>
11. Clark, C., Lee, K., Chang, M.-W., Kwiatkowski, T., Collins, M., & Toutanova, K. (2019). BoolQ: Exploring the surprising difficulty of natural yes/no questions. In *Proceedings of NAACL 2019*. <https://arxiv.org/abs/1905.10044>
12. Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2017). Pointer sentinel mixture models (WikiText-103). In *Proceedings of ICLR 2017*. <https://arxiv.org/abs/1609.07843>
