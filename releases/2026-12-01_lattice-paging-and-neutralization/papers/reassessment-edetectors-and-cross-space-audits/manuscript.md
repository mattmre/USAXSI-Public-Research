# Cross-Space E-Detectors, Kadane-Monoid Merkle Alarm Ledgers, Synchronized Span Handoffs, and Phase-Binding Audits

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-12-01 (`Cohort 2026-12-01`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-12-01_lattice-paging-and-neutralization`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/reassessment-edetectors-and-cross-space-audits/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research

## Abstract

Complex AI monitoring, retrieval-repair, and multi-agent memory pipelines easily accumulate unexamined statistical and architectural assumptions: sequential drift detectors claimed to be "anytime-valid" under empirical simulation thresholds, LLM-as-a-judge proxies assumed calibrated across domain shifts, ridge-regressed cross-model KV transfers expected to preserve exact answers, and oscillatory hidden-state interventions hypothesized to steer delayed recall. We report the complete **33-experiment sequential-monitoring and cross-space evaluation suite** (`Check C01..12`, `Eval-M02`, `Eval-M08`, `Eval-M13`, `Eval-M17`, `Eval-M21`;) together with higher-order **Phase-Binding Studies** (`whistle_recall`, `phase_binding`, `phase_triples`;).

**Four systems advances** survived strict pre-registered gates, accompanied by verified engineering fixes (`Check C03/06`, `Check C08`, `Check C09`) and one mechanistic discovery (`Phase-Bind` three-way binding):

1. **Kadane-Monoid Merkle-PCC Selective Alarm Ledger (`Eval-M24`):** Embedding the associative Kadane [11] maximum-subarray monoid $(S, P, U, M)$ inside a binary Merkle [7] commitment tree over 4,096 sequential log-likelihood-ratio leaves allows selective multi-tenant disclosure of $k = 8$ records with **0 / 1,200 hostile tampers accepted**, **0 non-disclosed tenant records exposed** (vs. **4,088** exposed by a plain HMAC chain), **0.4689 ms p95** verification vs. **15.3188 ms** (**32.7× faster**), and **7,016 B** vs. **200,704 B** proof size (**28.61× smaller**), while cryptographically authenticating the global maximum CUSUM score (`12.1377` nats).
2. **E-Attributed Closed-Loop Surgical Remediation (`Eval-M25`):** Coupling sequential drift attribution with targeted remediation achieved **100.0% root-cause localization accuracy**, **0.1244** surgical-to-global compute ratio (`9.167` vs. `73.667`), and **+48.20 (`95% CI [44.12, 52.11]`, $n = 300$)** lower total regret than global rollback (`212.693` vs. `260.892`; `385.033` no remediation)—while honestly losing on total regret to an `always_full_resident_reembed` baseline (`140.0` regret) that spends **15.3× more remediation compute** (`140.0` vs. `9.167`). On the real BEIR [9] anchor, 20% surgical re-embedding recovered `0.148959 -> 0.162179` nDCG vs. `0.274973` full 100% re-embed (~**10.5%** of the full nDCG gap). Thus `Eval-M25` advances strictly as a compute-efficient improvement over alarm-plus-global-rollback, not the minimum-regret unconstrained policy.
3. **Synchronized TTFT Extractive Span Handoff vs. Cross-Model KV Transfer (`Eval-M15`):** At 7,373 mean context tokens (`ctx_6k`, $n = 35$), `cpu_bm25_2hop_span_handoff` matched full native exact match (**1.00 vs. 1.00 EM**) with **314 B** payload versus **271,808,805 B** full native (**865,633× smaller payload**), **51.37 ms** vs. **1,248.58 ms** local p95 TTFT (**24.31× faster**; **66.6× faster** over 1 Gbps WAN, `51.37` vs. `3,423.05 ms`), and **4.48× faster** 8-token total time (at `ctx_2k`, `6.67×` local p95 TTFT and **1.81×** 8-token total)—whereas cross-model Ridge KV transfer (`Eval-M05`, `Eval-M11`, `Eval-M15`) scored **0.00% EM** (`KILLED`) and `Eval-M18` mapped the exact zero-overlap semantic-paraphrase boundary (`HOLD`).
4. **Correlation-Safe Debiased Joint 3-Space Shiryaev–Roberts E-Detector (`Eval-M09`):** Across 80 live coupled agent episodes per arm spanning retrieval harm, tool-choice regret, and `GhostKV` fault signals (`mean_offdiag_correlation = -0.1004`, noisy judge `fnr = 0.10`, `fpr = 0.08`, $\varepsilon = 0.05$), correlation-safe debiased joint SR achieved **100.0% power by 100 labels** on gradual linear ramps (`64.5` median labels vs. `94.0%` best marginal) and **99.33% power by 100 labels** on intermittent bursts (`35.0` median labels vs. `88.0%` best marginal) at **0.00% false alarms (`UB95 = 1.26%`)**—extending `Eval-M01` (separately `regime-bounded`, which saved `21.5` labels at `0.0067` FA on step shifts).
5. **Verified Engineering Fixes & Higher-Order Fact Binding (`Check C03/06`, `Check C08`, `Check C09`, `Phase-Bind`):** Fixed `int16` dot-product overflow via `int32` accumulation (**0/1,000 top-1 inversions** at **75.0% byte reduction**, retiring hash-hybrid in `Check C06`), verified zero-shift deadzone gating (`0.0` vs. `0.0099996` legacy inflation in `Check C08`), showed that commutator norms explain worst-drop composition harm in the held-out fit (`cv_r2 = 1.0`) while order-gap `cv_r2` is `0.0567` and `improves_beyond_commutator_norms` is `false` (`Check C09`), and established strong higher-order multi-attribute fact binding [8] in `Qwen3.5-2B-Base` (`Phase-Bind`: **+25.69 pp** mass above independent marginals on color–shape pairs; **+4.53 pp** and **+5.34** signed three-way log-odds above exact pairwise maximum entropy on 3-attribute parity triples).

Equally central are **twenty-eight honest kills, holds, and self-demotions**: `Eval-M20` **demoted `Check C12` from anytime-valid to empirically calibrated** under real uninjected shifts (`pass_eps_0p02 = false`, `pass_eps_0p05 = false`); `Eval-M22` (`HOLD`) bounded tripwire-IPW active audit to `11%` label reduction (`< 30%` gate); `Eval-M23` (`HOLD`) exposed severe real LLM-judge (`Qwen2.5-1.5B-Instruct`) miscalibration across FiQA/NFCorpus/SciFact (`FPR 30.6%–69.6%` on human gold hits); `Check C01/03/04/05/10/11` and `Eval-M03`, `Eval-M05`, `Eval-M06` cleanly killed variance masks, cold I/O certs, repairability triggers (`0.4178` / `0.6712` AUROC), 200-label betting e-processes, three-way futility routing, Ridge KV transfer, and cross-modal DINOv2 hub backfill (`FastFill` won `0.4719` vs. `0.4012`); and **the Phase-Binding Suite** proved that while sinusoidal/pulse drive order survives cleanly in Layer 15 traces (`88.0%–93.8%` post-drive decoding), reversing drive order changes **0/96** color and **0/192** pulse-reversed binding answers, and spectral/phase/layer-stacking features never beat the compact baseline.

**Keywords:** e-detectors; Shiryaev-Roberts; Ville inequality audit; Kadane-Monoid Merkle tree; selective disclosure; closed-loop surgical remediation; extractive span handoff; LLM-as-a-judge PPI calibration; phase binding; higher-order fact binding

## 1. Introduction

This investigation expanded from core storage and provenance primitives into **cross-space observability, sequential drift detection, active auditing, cross-model agent handoff, and recurrent state-trajectory binding**. Whenever an exploratory pilot showed promise—such as `Check C12`'s 94%–97% Shiryaev–Roberts detection rate at 20–48 labels, `Eval-M11`'s 315-byte extractive span handoff, or Layer-15 post-drive phase persistence in `Qwen3.5-2B-Base`—our protocol required an immediate adversarial reassessment pass designed specifically to break the claim.

This paper consolidates all **33 sequential-monitoring, cross-space handoff, and phase-binding studies** into a unified mathematical and empirical ledger. Readers can trace every positive advance alongside every self-demotion (`Eval-M20`), miscalibration boundary (`Eval-M23`), scope ceiling (`Eval-M16`, `Eval-M22`, `Eval-M23`, `Eval-M26`), and clean kill (`Check C01/03/04/05/10/11`, `Eval-M03`, `Eval-M05`, `Eval-M06`, `Phase-Bind` drive-steering).

## 2. Related Work

### 2.1 Sequential change-point detection, e-processes, and Prediction-Powered Inference

Page's CUSUM [1] and Shiryaev–Roberts (SR) [2] procedures detect mean or distribution shifts online by accumulating likelihood ratios. Modern anytime-valid inference replaces fixed-horizon p-values with **e-processes**—nonnegative supermartingales under $H_0$ obeying Ville's inequality $\mathbb{P}_{H_0}(\exists t : E_t \ge 1/\alpha) \le \alpha$ [3,4], including betting martingales for bounded means [10]—and **e-detectors** [5] combining reset/sum structures with strict false-alarm bounds. When human gold labels are scarce, **Prediction-Powered Inference (PPI)** [6] uses an inexpensive ML/LLM proxy plus a small labeled audit stream to construct valid confidence intervals. Our `Check C10`, `Eval-M20`, `Eval-M22`, and `Eval-M23` rigorously test where betting martingales [10], Ville's analytical threshold (`1/alpha = 20.0`), IPW active sampling, and real 1.5B LLM-judge PPI hold versus break on real BEIR [9] retrieval shifts.

### 2.2 Authenticated monoid trees and selective multi-tenant audit

Standard append-only audit logs use linear hash/HMAC chains, forcing an external auditor to read all $N$ records (exposing all sibling tenants) to verify any aggregate statistic. Binary Merkle trees [7] authenticate hierarchical range summaries with $O(\log N)$ inclusion paths. In `Eval-M24`, we embed Bentley's associative **Kadane maximum-subarray monoid** [11] into a Merkle-PCC tree so any verifier holding the 32-byte root can authenticate the global maximum CUSUM drift excursion while inspecting only $k = 8$ tenant-authorized leaves (`0` sibling leaks).

### 2.3 Multi-agent context transfer and neural binding assays

Transferring context between distinct LLM architectures (`Qwen2.5-1.5B -> Qwen2.5-3B`) via linear/Ridge KV-space projection has been proposed to avoid re-prefill. `Eval-M05`, `Eval-M11`, `Eval-M15`, and `Eval-M18` pit dense/GhostKV Ridge transfer directly against 314-byte extractive span handoffs under synchronized TTFT and WAN bandwidth accounting. Separately, mechanistic studies of neural entity binding [8] ask whether oscillatory phase or cross-layer transfer products carry causal recall authority; the Phase-Binding Suite tests this directly via matched sinusoidal/pulse interventions and three-attribute parity triples on `Qwen3.5-2B-Base`.

## 3. Mathematical Formulations and Proofs

### 3.1 E-Detectors, Ville's Inequality, and Why `Eval-M20` Demoted `Check C12`

Let $Y_t \in \{0, 1\}$ indicate a tail-harm event at labeled step $t$ with pre-shift null rate $p_0$ and post-shift alternative $p_1 > p_0$. The single-step likelihood-ratio e-value is:

$$
\Lambda_t(p_0, p_1) \;=\; \left(\frac{p_1}{p_0}\right)^{Y_t} \left(\frac{1 - p_1}{1 - p_0}\right)^{1 - Y_t}, \qquad \mathbb{E}_{H_0}[\Lambda_t] = 1.
$$

The CUSUM and Shiryaev–Roberts e-detectors evolve as:

$$
C_t \;=\; \max\!\bigl(1,\; C_{t-1}\bigr)\,\Lambda_t, \qquad R_t \;=\; \bigl(1 + R_{t-1}\bigr)\,\Lambda_t \qquad (C_0 = 1,\; R_0 = 0).
$$

**Remark (Why Simulation-Calibrated Thresholds Are Not Anytime-Valid Under `Eval-M20`).** In `Check C12`, empirically calibrated thresholds ($C_{\mathrm{thr}} = 1.7963$ / $2.7372$; $R_{\mathrm{thr}} = 83.76$ / $320.67$) yielded 94.3%–97.0% detection within 200 labels on an injected step shift ($p_0 = 0.2135 \to p_1 = 0.3375$). However, for a strict simulation-free Ville bound at $\alpha = 0.05$ (`ville_threshold_no_sim = 20.0`), $R_t$ is *not* a supermartingale under $H_0$ ($\mathbb{E}_{H_0}[R_t] = t$, so $R_t$ only bounds Average Run Length $\mathrm{ARL}_0 \ge A$, not anytime-valid Type-I probability $\le 1/A$ over unbounded horizons!). When `Eval-M20` enforced true Ville-valid $p_1$-free optional-stopping mixtures (`thr = 20.0`) on **real uninjected shifts** (`real_stale_encoder_uninjected`: `0.2176 -> 0.2690`; `real_scifact_to_fiqa`: `0.1972 -> 0.2433`), 200-label power collapsed to **12.8%–38.3%** (`optional_stopping_sr_p1free`) and **7.0%–14.0%** (`ville_prior_restart_p1free`), failing both `pass_eps_0p02` and `pass_eps_0p05`. Under pre-registered evaluation criteria, `Check C12` is therefore formally **demoted from anytime-valid to empirically calibrated** (valid strictly for fixed-horizon ARL / simulation-calibrated monitoring).

### 3.2 Associative Kadane-Monoid Merkle-PCC Selective Alarm Ledger (`Eval-M24`)

Let each log entry $i \in \{0, \dots, N-1\}$ carry an additive CUSUM log-likelihood increment $x_i = \log \Lambda_i \in \mathbb{R}$. Allowing the empty subarray (so $\log C_t \ge 0$), the running CUSUM statistic satisfies the classical identity:

$$
\max_{0 \le t < N} \log C_t \;=\; \max\!\left(0,\; \max_{0 \le a \le b < N} \sum_{i=a}^{b} x_i\right),
$$

which is the non-negative **maximum contiguous subarray sum** over $(x_0, \dots, x_{N-1})$ [11]. Define the 4-tuple summary for any contiguous interval $I$:

$$
\Phi(I) \;=\; \bigl(S(I),\; P(I),\; U(I),\; M(I)\bigr) \;\in\; \mathbb{R}^4,
$$

storing total sum $S$, maximum non-negative prefix sum $P \ge 0$, maximum non-negative suffix sum $U \ge 0$, and maximum non-negative subarray sum $M \ge 0$ (with leaf summary $\Phi(\{i\}) = (x_i, \max(0, x_i), \max(0, x_i), \max(0, x_i))$, matching the `Eval-M24` empty-subarray convention $\max(0, \cdot)$). For adjacent intervals $I_L, I_R$, define the merge operator $\oplus$:

$$
\bigl(S_L, P_L, U_L, M_L\bigr) \oplus \bigl(S_R, P_R, U_R, M_R\bigr)
\;=\;
\Bigl(S_L + S_R,\; \max(P_L, S_L + P_R),\; \max(U_R, U_L + S_R),\; \max(M_L, M_R, U_L + P_R)\Bigr).
$$

**Theorem 1 (Associativity and Zero-Sibling-Leak Merkle Soundness of Kadane-Monoid Commitment).** *The operation $\oplus$ forms an associative monoid on $\mathbb{R}^4$ with identity $(0, 0, 0, 0)$. Storing `(digest, Phi(I))` at every internal node of a collision-free binary Merkle tree binds the root digest $R_{\mathrm{tree}}$ to the exact global maximum CUSUM excursion $M([0, N-1])$. Given any selective disclosure subset $K \subset \{0, \dots, N-1\}$ of size $|K| = k$, a pruned Merkle proof of $O(k \log(N/k))$ sibling `(digest, Phi)` pairs verifies both exact inclusion of all $k$ disclosed records and the exact global max CUSUM $M([0, N-1])$ while revealing **zero raw records** from $\{0, \dots, N-1\} \setminus K$.*

*Proof.* Associativity follows directly from exact decomposition of prefix, suffix, and interior subarrays across any 3-way split $I_1 \cup I_2 \cup I_3$: every contiguous subarray lies entirely inside $I_1$, $I_2$, or $I_3$, or crosses the $I_1|I_2$, $I_2|I_3$, or both boundaries (contributing $U_1 + S_2 + P_3$), matching both $((I_1 \oplus I_2) \oplus I_3)$ and $(I_1 \oplus (I_2 \oplus I_3))$. Because every internal node hashes `(child_L.digest, child_L.Phi, child_R.digest, child_R.Phi)` under collision-free SHA-256, altering any leaf increment $x_i$ or forging any intermediate `Phi` tuple changes $R_{\mathrm{tree}}$ with overwhelming probability, while untouched sibling subtrees expose only their 32-byte digest and 4-float summary—zero tenant payloads (`0` vs. `4,088` exposed in `Eval-M24`). $\square$

### 3.3 Higher-Order Fact Binding vs. Pairwise Maximum Entropy (`Phase-Bind`)

For a prompt reporting four three-attribute triples $\mathcal{R} \subset \{0, 1\}^3$ of parity $s \in \{+1, -1\}$ (even $s = +1$ or odd $s = -1$)—constructed so that all unigram and pairwise bigram counts are **identically balanced** across both parities—let $p_{\mathrm{model}}(a, b, c)$ be the LLM's normalized sequence probability over the 8 candidate triples and $p_{\mathrm{maxent}}^{(2)}(a, b, c)$ be the unique exact pairwise maximum-entropy distribution matching all three pairwise marginals of $p_{\mathrm{model}}$. The **three-way binding excess** $\Delta_3 = \sum_{x \in \mathcal{R}} \bigl(p_{\mathrm{model}}(x) - p_{\mathrm{maxent}}^{(2)}(x)\bigr)$ and the **signed three-way log-odds interaction**

$$
\theta_{123}^{\mathrm{signed}} \;=\; s \sum_{(a,b,c) \in \{0,1\}^3} (-1)^{a + b + c} \log p_{\mathrm{model}}(a, b, c)
$$

are strictly zero for *any* model reducible to pairwise associations, isolating genuine three-way compositional binding directly from next-token probabilities.

## 4. Complete 33-Experiment Sequential-Monitoring Audit & the Phase-Binding Suite Empirical Ledger

### 4.1 Sequential-Monitoring Audit 01–12: Core Retrieval, Quantization, Triggers, and Initial E-Detectors

| ID | Verdict | Key Verified Metrics |
|---|---|---|
| **`Check C01`** | **KILL** (`variance-mask baseline falsified`) | `0/6` factorial centering×mask cells cleared advance gate. |
| **`Check C02`** | **HOLD** (`no learned adapter cleared threshold`) | Teacher 768D SciFact nDCG `0.628212`; repaired OPSD identical-KL `0.0`; no learned adapter beat frozen gate. |
| **`Check C03`** | **KILL** (`int16 overflow fixed via int32`) / **FIX (`int32`)** | Reproduced `int16` overflow (`[-17149, 32258]` inverted top-1) & fixed with `int32` (`[48387, 32258]`, 75.0% byte cut); killed cold I/O cert. |
| **`Check C04`** | **KILL** (`repairability trigger falsified`) | Strictly $O(d)$-invariant (`1.44e-7` diff), but `mean_repairable_vs_futility_auroc = 0.4178`, only `2/8` wins vs. score margin. |
| **`Check C05`** | **KILL** (`delayed shadow audit falsified`) | Pooled 3,813 real paired queries (`null_p0 = 0.2335`, `clean_tail = 0.2135`): static delayed shadow audit killed. |
| **`Check C06`** | **RETIRE HASH / KEEP `int32`** | `0/1,000` top-1 inversions vs. fp32 at `75.0%` byte reduction (`PASS`); hash-hybrid scored `0/3` wins vs. BM25 (retired). |
| **`Check C07`** | **HOLD** (`multi-domain distillation below threshold`) | Cross-lingual `paraphrase-multilingual-MiniLM` / `bge-m3` distillation remained below advance gate across 5 arms. |
| **`Check C08`** | **VERIFIED FIX / HOLD ADAPTERS** | Verified deadzone fix (`1e-8` shift = `0.0` vs. `0.0099996` legacy inflation); bounded adapters did not beat frozen baseline on NFCorpus/SciFact (only `pure_cayley` in NFCorpus float32 showed a tiny `+0.001048 CI [+0.000151, +0.002287]` lift, failing to transfer under int8). |
| **`Check C09`** | **VERIFIED / BOUNDED TO NORMS** | Across 60 adapter pairs, commutator norms explain worst-drop harm in the held-out fit (`cv_r2 = 1.0`), while order-gap `cv_r2 = 0.0567` (`max_order_gap = 0.004921`) and `improves_beyond_commutator_norms = false`. |
| **`Check C10`** | **KILL** (`betting e-process underpowered at 200 labels`) | Betting e-process [10] failed power gate at 200 labels (`0.2135 -> 0.3375`). |
| **`Check C11`** | **KILL** (`hybrid disagreement trigger below threshold`) | Hybrid disagreement trigger improved AUROC to `0.6712` (`3/8` wins vs. score margin) — still below kill gate. |
| **`Check C12`** | **ADVANCE → DEMOTED BY `Eval-M20`** | SR e-detector hit **94.3%** (`20` labels, $\varepsilon=0.02$) & **97.0%** (`48` labels, $\varepsilon=0.05$) vs. `0.0%–0.7%` static canary (`300–400` labels); **demoted to empirically calibrated by `Eval-M20`**. |

### 4.2 Multi-Space Monitoring & Handoff Evaluations: Multi-Space E-Detectors, Haar Adversarial Stress, Backfill Topology, and Span vs. KV Handoff

| ID | Verdict | Key Verified Metrics |
|---|---|---|
| **`Eval-M01`** | **HOLD** (`scoped to step shifts`) | Joint 3-space SR hit **98.0% detection** in **44.0 median labels** (`0.0067` FA) vs. **65.5** best marginal (`-21.5` labels saved), scoped to step shifts. |
| **`Eval-M03`** | **KILL** (`three-way futility router below baseline`) | Pooled $n=2,242$: vs. QPP `-0.00367 [-0.00790, +0.00078]`, vs. RASER `+0.00240 [-0.00321, +0.00896]`, `38.5%` escalation. |
| **`Eval-M04` / `Eval-M07` / `Eval-M12` / `Eval-M16`** | **SCOPE LIMIT / HOLD** (`Qwen2.5-3B`) | Adversarial multi-needle & redundant-loop Haar audits proved Haar certificates must be scoped to single-spike regimes; even with true `q_proj` sinks, micro-8 $V_\perp$, and deduplicated suffix LSE, loop FPFR stayed above gate (`0` winning arms). |
| **`Eval-M05`** | **KILL** (`cross-model Ridge KV projection falsified`) | Cross-model `Qwen-1.5B -> Qwen-3B` Ridge KV transfer (`n=60`): **0.00% EM** (`KL = 8.53–9.04`) vs. **100.0% EM** native prefill. |
| **`Eval-M06`** | **KILL** (`outperformed by FastFill`) | Flickr8K DINOv2-to-MiniLM (`n=400`): `FastFill` (`0.4719`) beat query-expected (`0.4012`, `CI [-0.114, -0.027]`) and uniform (`0.4187`). |
| **`Eval-M09`** | **`ADVANCE`** (`correlation-safe joint Shiryaev–Roberts`) | Live 80-ep coupled 3-space agent streams (`mean_offdiag_corr = -0.1004`; clean `[0.2625, 0.0, 1.0]` → deg `[0.75, 0.1625, 1.0]`, noisy judge `fnr=0.10, fpr=0.08`): **100.0%** power by 100 labels on linear ramp (vs. `94.0%` best marginal, `64.5` med. labels) and **99.33%** on intermittent bursts (vs. `88.0%`, `35.0` med. labels) at `0.00%` FA (`UB95 = 1.26%`). |
| **`Eval-M10` / `Eval-M14`** | **HOLD** (`topology Gini selector mixed`) | Topology-driven Gini switcher passed `3/6` (`Eval-M10`) and `4/7` LOCO / `3/7` zero-param (`Eval-M14`); worst-case regret `0.0509` vs. `0.0533` `FastFill`. |
| **`Eval-M11` / `Eval-M15`** | **`ADVANCE` (`Eval-M15` Pareto Dominates)** | At `ctx_6k` (`7,373` tok, $n=35$): `cpu_bm25_2hop_span_handoff` hits **1.00 EM**, **314 B** (vs. **271.8 MB** = **865,633×** cut), **51.37 ms** vs. **1,248.58 ms** local TTFT (**24.31×**), **66.6×** WAN TTFT (`3,423 ms`), **4.48×** 8-tok total (at `ctx_2k`: `6.67×` TTFT, **1.81×** 8-tok total); Ridge KV `0.00` EM. |
| **`Eval-M18`** | **HOLD** (`hybrid lexical-plus-dense boundary`) | Established the exact scope boundary: lexical span handoff dominates exact-identifier 2-hop, while zero-overlap semantic paraphrases require hybrid dense retrieval. |
| **`Eval-M19`** | **HOLD** (`UCB drift-monitor tradeoff`) | UCB judge-drift e-detector remained in tradeoff regime on coupled 3-space streams. |

### 4.3 the Sequential-Monitoring Suite (`Eval-M20`–`Eval-M26`): Validity Audit, Active Audit, Real LLM Judge, Merkle Alarm Ledger, Surgical Remediation, and Algebraic Downdate

| ID | Verdict | Key Verified Numbers |
|---|---|---|
| **`Eval-M20`** | **HOLD / DEMOTE `Check C12`** | Simulation-free Ville (`thr=20.0`) on real uninjected shifts (`0.2176->0.2690`, `0.1972->0.2433`): `0.0%`–`0.25%` oracle CUSUM power, `12.8%–38.3%` `optional_stopping_sr_p1free`, `7.0%–14.0%` `ville_prior_restart` (`pass_eps_0p02 = false`, `pass_eps_0p05 = false`). |
| **`Eval-M22`** | **HOLD** (`active label reduction < 30% threshold`) | `tripwire_ipw_joint_p2e` cut median labels `50.0 -> 44.5` (`11.0% < 30%` gate; `8.67%` power at `0.04` null FA); `ghostkv_conformal_p2e_marginal` achieved `99.0%` power at `0.0%` null FA (`0` labels), while `ppi_control_variate_p1free` hit `44.0%` power at `0.0667` null FA. |
| **`Eval-M23`** | **HOLD** (`uncalibrated small-LLM judge FPR`) | Real `Qwen2.5-1.5B-Instruct` judge vs. human qrels: **FiQA** `FPR = 69.63%`, `FNR = 15.11%` (clean judge `0.7167` vs. gold `0.3278`); **NFCorpus** `FPR = 30.56%`, `FNR = 29.76%`; **SciFact** `FPR = 39.25%`, `FNR = 17.39%`. |
| **`Eval-M24`** | **`ADVANCE` (Kadane Merkle Ledger)** | $N = 4,096$ leaves, $k = 8$ disclosed: **0/1,200** tampers accepted, **0** sibling records exposed (vs. **4,088** HMAC chain), **0.4689 ms** vs. **15.3188 ms** p95 (**32.7×**), **7,016 B** vs. **200,704 B** (**28.61×**), global max CUSUM `12.1377` nats. |
| **`Eval-M25`** | **`ADVANCE` (Surgical vs. Rollback)** | **100.0%** root-cause localization, **0.1244** compute ratio vs. rollback (`9.167` vs. `73.667`), **+48.20 `[44.12, 52.11]`** regret saving vs. global rollback (`212.693` vs. `260.892`; `385.033` none), **BUT loses on regret to `always_full_resident_reembed` (`140.0` regret at `140.0` compute = `15.3×` higher compute)**; BEIR anchor `0.1490 -> 0.1622` surgical 20% vs. `0.2750` full (~10.5% of nDCG gap). |
| **`Eval-M26`** | **HOLD** (`causal collar residue AUROC = 1.00`) | Algebraic $O(dh)$ centroid downdate (`Qwen2.5-3B`): **2.40×** faster (`25.27` vs. `60.61 ms`), `90.00%` survivor EM (`downdate_collar16`) vs. `88.33%` (`stale_centroid`), **BUT `AUROC = 1.0000`** even with 16-tok collar (vs. **0.5000** clean re-prefill, whose test branch had a prompt-alignment scorer mismatch on survivor EM). |

### 4.4 the Sequential-Monitoring SuiteB: Whistle-Recall, Phase-Binding, and Three-Attribute Parity

Evaluated on pinned `Qwen/Qwen3.5-2B-Base` (float32, eager attention, TF32 disabled, cloud Blackwell G4 and Tesla T4):

1. **Whistle-Recall Pilot (192 held-out prompts, 167 color responses):** Adding Layer-15 post-drive spectral amplitude at the two Layer-7 drive frequencies (3 and 7 cycles/32 tokens) **hurt** recall prediction: accuracy fell from **77.2% to 73.7%**, and log loss increased from **0.453 to 0.485** (paired 95% family-bootstrap CI for increase: `+0.003` to `+0.071`). Reciprocal-history separation ended at `74.47%` under sham vs. `74.53%` under dual tones (`+0.00056 [-0.00172, +0.00290]`), showing no induced convergence.
2. **Drive Order Survives in Hidden Traces Yet Does Not Steer Recall:** Layer 15 detected applied drive order on **100%** of pairs during forcing and still decoded post-drive order on **90.6% (`[82.3, 97.9]`)** (color phase) / **89.6% (`[79.2, 97.9]`)** (color pulse) and **88.0% (`[79.7, 95.3]`)** / **93.8% (`[87.5, 99.0]`)** (binding). Yet reversing phase lead or sequential pulses changed **0/96** generated color answers, **0/192** pulse-reversed binding answers, and only **2/192** (`1.0% [0.0, 2.6]`) phase-reversed binding answers (both named-to-incomplete; **0/192** both-named swaps, **0/192** restricted-winner flips). Adding post-drive phase/lag changed held-out log loss by `-0.0145 [-0.0452, +0.0122]` (retro), `+0.0048 [-0.0132, +0.0252]` (fresh color), and `-0.0080 [-0.0230, +0.0049]` (binding) — **null**.
3. **Strong Higher-Order Compositional Fact Binding:** On 192 held-out sham binding prompts, greedy decoding emitted **170 recorded pairs, 0 recombined pairs, 22 incomplete**; sequence probability placed **88.32%** mass on recorded pairs vs. **62.63%** independent marginal product (**+25.69 pp `[+23.38, +28.13]`**; log-odds **+4.00 `[3.72, 4.29]`**; `+21.21 pp` on 56 once-each prompts). On the 64 balanced three-attribute parity prompts (32 families × 2 parities, identical unigrams and bigrams), sham placed **86.07% `[82.72, 89.18]`** mass on the four recorded triples vs. **81.55% `[77.68, 85.14]`** for the exact pairwise maximum-entropy distribution (**+4.53 pp `[+3.39, +5.68]`**, signed three-way log-odds **+5.34 `[+4.72, +6.00]`**, **64/64** restricted winners recorded), while drive reversal still caused **0/64** flips.
4. **Complex Readout Baselines Killed:** Multi-layer sentence-boundary readouts (`-0.236` / `-0.322` nats), 5-layer stacking (`-0.038` / `+0.017` nats), adaptive context gating (`-0.288 [-0.569, -0.091]` nats), sentence products (`1.381` vs. `1.084` nats compact baseline), and forward-ordered cross-layer matrix products (`-0.015` / `-0.0021` nats) all failed to beat the compact baseline.

### 4.5 Architectural Triage Rules Derived from the 33-Study Evaluation

Taken together, the 33 sequential-monitoring and phase-binding studies yield five concrete engineering rules:
1. **Treat Shiryaev–Roberts e-detectors as empirically calibrated ARL monitors (`Eval-M20`), never as simulation-free anytime-valid Ville bounds at 200 labels under `+0.05` real shifts.**
2. **Use Kadane-Monoid Merkle-PCC (`Eval-M24`) specifically for multi-tenant selective disclosure (`0` sibling leaks, `32.7×` faster, `28.6×` smaller)**; for single-tenant full-log replay, a plain HMAC chain already suffices.
3. **Prefer 314-byte extractive span handoff (`Eval-M15`) over cross-model Ridge KV projection (`Eval-M05`: `0.00%` EM)** whenever cooperating heterogeneous agents share an identifier-grounded context (`24.3×` local / `66.6×` WAN TTFT win), adding dense hybrid retrieval for zero-overlap paraphrases (`Eval-M18`).
4. **Never deploy uncalibrated small LLM judges (`Qwen2.5-1.5B-Instruct`, `Eval-M23`: `30.6%–69.6%` FPR) inside PPI drift monitors without direct human-label calibration.**
5. **Do not conflate hidden-state decodability with causal steering (`Phase-Bind`):** Layer-15 phase persistence (`88%–94%`) coexists with `0/96` and `0/192` behavioral steering effects, while genuine higher-order fact binding (`+5.34` three-way log-odds) is observed directly in sequence probabilities without induced phase-steering flips.

## 5. Limitations

1. **Simulation-calibrated vs. anytime-valid scope:** Following `Eval-M20`, Shiryaev–Roberts e-detectors (`Check C12`, `Eval-M09`) are validated as empirically calibrated ARL/fixed-horizon monitors, not simulation-free anytime-valid Ville tests at 200 labels under small uninjected shifts (`+0.05` rate deltas).
2. **Real judge calibration prerequisite:** `Eval-M23` demonstrates that off-the-shelf 1.5B LLM judges exhibit 30.6%–69.6% false-positive rates on human gold hits; PPI monitoring requires either substantially stronger calibrated judges or direct label sampling.
3. **Closed-loop simulation anchor:** `Eval-M25` anchors regret calculations to real BEIR nDCG transitions, while closed-loop alarm-to-remediation episodes were simulated over real coupled pools (`n=300`); live production streaming deployment remains outside the scope of this study.

## 6. Conclusion

Relentless self-auditing yields durable infrastructure primitives. Out of 33 reassessment and sequential-monitoring evaluations plus the oscillatory phase-binding suite, **four concrete systems advances** emerged cleanly—the **Kadane-Monoid Merkle-PCC selective alarm ledger** (`32.7×` faster, `28.6×` smaller, `0` sibling leaks, `0/1,200` tampers), **e-attributed surgical remediation** (`100%` localization, `0.124×` compute and `+48.20` regret saving vs. global rollback, while trailing `always_full_resident_reembed` on regret at `15.3×` lower compute), **synchronized 314-byte extractive span handoff** (`24.3×` local / `66.6×` WAN TTFT speedup at `ctx_6k`, `1.81×` 8-tok total at `ctx_2k`, `1.00` EM), and **correlation-safe joint 3-space SR monitoring** (`100.0%` linear-ramp / `99.33%` intermittent-burst power at `0.00%` FA)—paired with verified `int32` overflow and deadzone fixes and the mechanistic discovery of strong three-way compositional fact binding (`+5.34` signed log-odds) in `Qwen3.5-2B-Base`. Publishing all 28 kills, holds, and self-demotions (`Eval-M20` demoting `Check C12`, `Eval-M23` judge miscalibration, `Eval-M26` algebraic downdate residue and clean-reprefill `0.00%` EM anomaly, `Eval-M05` Ridge KV failure, and `Phase-Bind` drive-steering null) keeps the entire archive rigorously honest.

## Availability

This manuscript (`manuscript.md`), its typeset PDF (`paper.pdf`), BibTeX citation record (`citation.bib`), and the structured quantitative summary tables (`results/RESULTS.md` and JSON summary) are openly archived under the Apache-2.0 License in the USAXSI Public Research repository (https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-12-01_lattice-paging-and-neutralization) and on the canonical USA Nexus Super Intelligence research portal (https://usaxsi.com/research/papers/reassessment-edetectors-and-cross-space-audits/). Internal exploratory runner scripts and historical intermediate working snapshots not required to inspect the reported specifications and summary metrics are omitted from this public archive.

## 8. Ethics

Statistical monitoring claims directly affect operational safety and regulatory compliance. Demoting our own `Check C12` advance in `Eval-M20` and publishing `Eval-M23`'s real LLM-judge false-positive rates (`30.6%–69.6%`) prevents operators from relying on invalid anytime-valid guarantees or uncalibrated automated judges. All evaluations used public benchmarks (`BEIR` FiQA/NFCorpus/SciFact, `Flickr8K`) and synthetic phase-binding prompts with zero private data.

## 9. References

1. Page, E. S. (1954). Continuous inspection schemes. *Biometrika, 41*(1–2), 100–115. <https://doi.org/10.1093/biomet/41.1-2.100>
2. Shiryaev, A. N. (1963). On optimum methods in quickest detection problems. *Theory of Probability & Its Applications, 8*(1), 22–46. <https://doi.org/10.1137/1108002>
3. Ramdas, A., Grünwald, P., Vovk, V., & Shafer, G. (2023). Game-theoretic statistics and safe anytime-valid inference. *Statistical Science, 38*(4), 576–601. <https://arxiv.org/abs/2210.01948>
4. Ville, J. (1939). *Étude critique de la notion de collectif*. Gauthier-Villars, Paris.
5. Shin, J., Ramdas, A., & Rinaldo, A. (2024). E-detectors: A nonparametric framework for sequential change detection. *New England Journal of Statistics in Data Science, 2*(2), 229–260. <https://arxiv.org/abs/2203.03532>
6. Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I., & Zrnic, T. (2023). Prediction-powered inference. *Science, 382*(6671), 669–674. <https://doi.org/10.1126/science.adi6000>
7. Merkle, R. C. (1987). A digital signature based on a conventional encryption function. In *CRYPTO '87* (pp. 369–378). <https://doi.org/10.1007/3-540-48184-2_32>
8. Feng, J., & Steinhardt, J. (2024). How do language models bind entities in context? In *Proceedings of ICLR 2024*. <https://arxiv.org/abs/2310.17191>
9. Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models. In *NeurIPS 2021 Datasets and Benchmarks*. <https://arxiv.org/abs/2104.08663>
10. Waudby-Smith, I., & Ramdas, A. (2024). Estimating means of bounded random variables by betting. *Journal of the Royal Statistical Society Series B, 86*(1), 1–27. <https://arxiv.org/abs/2010.09686>
11. Bentley, J. (1984). Programming pearls: Algorithm design techniques (Kadane's algorithm). *Communications of the ACM, 27*(9), 865–871. <https://doi.org/10.1145/358234.381162>
