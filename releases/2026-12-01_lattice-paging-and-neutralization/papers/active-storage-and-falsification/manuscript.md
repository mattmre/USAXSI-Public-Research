# What Survives Pre-Registered Kill Gates: Active Hub-Query Backfill, Conformal Cascade Routing, MoE Lookahead Prefetching, Unbuffered NVMe Coalescing, and Seven Honest Negative Controls

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-12-01 (`Cohort 2026-12-01`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-12-01_lattice-paging-and-neutralization`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/active-storage-and-falsification/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research

## Abstract

Empirical AI infrastructure research suffers from severe publication bias: clever architectural ideas that tie or lose to simpler baselines on real hardware are routinely tuned post hoc or quietly abandoned without public record, leaving downstream engineering teams to rediscover the same dead ends at high compute cost. Under pre-registered evaluation thresholds, we executed a **Nine-Track Speed, Retrieval, and Training Screening Suite**—nine distinct, pre-registered systems lanes evaluated on discrete cloud GPUs (`A100-80GB`, `RTX PRO 6000 Blackwell`, `L4-24GB`) with zero post-hoc threshold adjustment—paired with an unbuffered workstation PCIe Gen4 NVMe I/O verification (`NVMe-Verify-A`, 3/3 PASS).

Three systems mechanisms survived scrutiny (two full passes plus one bounded partial gain):

1. **Active Hub-Query Backfill (`Track 1`, `validated`, `overall_pass = true`):** Prioritizing index re-embedding by query-touched hub mass across **3/3 CQADupStack retrieval domains (`92,811` documents from one benchmark family, zero qrel leakage)** cut GPU re-embedding budget by **$\ge 2\times$** to reach target `nDCG@10`, beating `FastFill` by **+4.76 percentage points** (`LCB95 = +2.94 pp`) and uniform random backfill by **+4.11 pp** (`LCB95 = +2.22 pp`) at 20% migration budget on the **pooled 750-query gate** (clearing the strict `> +1 pp` LCB95 over both baselines on **1/3 individual domains**, with **0/3 domains** triggering the within-1-pp kill rule).
2. **Conformal Cascade Routing (`Track 3`, `bounded partial gain`, `overall_pass = false`):** Calibrating fast-to-large model escalation via Learn-Then-Test (`LTT`) [1] failed its strict all-3-task overall gate (`overall_pass = false`; mean throughput speedup **3.53×** vs. 5× gate, mean p95 latency ratio **0.69×**, and 7/8 live gates on Bundle `#62` at `237 ms` batch latency), yet delivered clear bounded gains: **4.83×** throughput on Task 3 (`relevance_rerank`) at **0/360 disagreements (`0.00%`, `CP_UB95 = 0.83%`)**, **5.07×** mean throughput (`0.70×` p95 latency speedup) on Task 1 (`wild_revision_triage`) at **5/360 disagreements (`1.39%`, `CP_UB95 = 2.90%`)**, and automatic **100% safe fallback** (`0/360`, `CP_UB95 = 0.83%`) on adversarial out-of-distribution Task 2 (`code_bug_triage`).
3. **25% LRU + 1-Layer Lookahead MoE Prefetching (`Track 4`) and Unbuffered Contiguous NVMe Coalescing (`NVMe-Verify-A`, `3/3 PASS`):** On SSD-offloaded `OLMoE-1B-7B` [2], a simple 25% LRU expert cache paired with deterministic 1-layer lookahead prefetch achieved **2.42× decode speedup** (4.73 vs. 1.95 tok/s) and **56.3% fewer disk reads** at **100.0% exact token parity**—whereas our fancier algebraic virtual-expert skipping bound (`MA2`) skipped **0.0%** of experts and was killed. On physical Windows PCIe NVMe (`NVMe-Verify-A`), sector-aligned `FILE_FLAG_NO_BUFFERING` delivered **2.795 GB/s** sustained read (`+0.09 MiB` OS `SystemCache` delta vs. `+64.0 MiB` buffered write) and **68.15×** contiguous 1 MiB `R3` coalescing speedup over 256 scattered 4 KiB reads (0.449 vs. 30.608 ms).

Seven candidate hypotheses across the nine screening tracks (six standalone killed lanes plus the killed `MA2` skipping branch inside `Track 4`) triggered their pre-registered kill gates and are reported with full mathematical failure analysis: (i) Python `mmap` 1-bit angle scanning vs. `int8` (`Track 2`: 0.88× QPS despite 31.75× compression and 92.94% fp32 recall, later productively repurposed in L1/L2 RAM as our `< 0.3 ms` tool router in our companion routing benchmarks); (ii) `MA2` virtual-expert skipping (`Track 4`: 0.0% skips; naive `k=4` drops rollout agreement to 22.5%); (iii) custom Triton Chunked-WY vs. `torch.compile` (`Track 5`: 1.19×–1.29× vs. 1.5× gate despite `max_abs_err = 1.27e-7`, 24.42× vs. recompute, and 4.68× vs. HF+clone); (iv) repaired `OPSD` distillation vs. `MarginMSE` (`Track 6`: +1.57 pp over Procrustes MSE, but −0.87 pp behind `MarginMSE`, 0.6003 vs. 0.6090); (v) `EGGROLL-ES` 1-bit warmstart vs. `STE-QAT` (`Track 7`: exact tie at 0.36073; standalone ES 0.33543 trails `ITQ` 0.35572); (vi) `S5` reflection unlock $\beta \in (1, 2)$ on hybrid `Qwen3.5-2B` (`Track 8`: reaches `max_beta = 1.9922` and cuts WikiText PPL 14.5%, beats attention-only LoRA by +4.17 pp, but trails standard $\beta \in (0,1)$ DeltaNet LoRA by −0.93 pp); and (vii) `Scoped-Recurrence` (`Track 9`: passes 7/7 algebraic gates with `1.57e-4` leak vs. `5.06e7` unconstrained blowup and +1.94 pp absolute collateral reduction, but 2.05% relative cut falls below its 20% gate).

**Keywords:** pre-registered kill gates; active hub-query backfill; embedding migration; Learn-Then-Test conformal cascade; Mixture-of-Experts prefetching; unbuffered NVMe I/O; Triton Chunked-WY; MarginMSE distillation; STE-QAT; negative controls

## 1. Introduction

Infrastructure research for retrieval, storage, and LLM inference operates in an asymmetric incentive landscape. Complex methods—custom Triton kernels, evolutionary quantization warmstarts, algebraic MoE expert skipping, novel distillation objectives, and spectral-unlock parameterizations—read impressively in abstracts and ablation tables, yet frequently lose to well-engineered conventional baselines (`MarginMSE`, `STE-QAT`, `torch.compile`, 25% LRU + 1-layer lookahead, standard `int8` GEMV) once evaluated under identical wall-clock budgets, memory accounting, and held-out splits.

In the USA Nexus Super Intelligence (XSI) program, the Nine-Track Screening Suite was designed as a **high-throughput falsification gauntlet** executed prior to committing expensive multi-week cluster budgets. Every candidate hypothesis was assigned a **pre-registered kill gate** under pre-registered evaluation criteria before a single GPU kernel executed:

- Any retrieval migration method had to beat both uniform backfill and `FastFill` across 3/3 full real corpora with zero qrel leakage and strictly positive lower 95% confidence bounds (`LCB95 > 0`).
- Any custom GPU kernel (`Track 5`) had to exceed PyTorch's native `torch.compile` by $\ge 1.5\times$ at parity (`max_abs_err <= 1e-5`), not merely beat eager-mode recomputation.
- Any distillation, quantization, or recurrent-architecture modification (`Track 6`, `Track 7`, `Track 8`, `Track 9`) had to beat the strongest conventional baseline (`MarginMSE`, `STE-QAT`, $\beta \in (0,1)$ DeltaNet LoRA, or a $\ge 20\%$ relative collateral reduction) on matched compute budgets.

This paper reports all **nine screening tracks** plus our bare-metal Windows unbuffered NVMe verification (`NVMe-Verify-A`) with complete mathematical derivations of both the winning mechanisms and the exact reasons each killed idea failed—demonstrating how fast, honest falsification directly engineered the winning companion paging and monitoring stack.

## 2. Related Work

### 2.1 Embedding migration and partial index backfill

Upgrading dense retrieval indices to newer embedding encoders typically requires costly full-corpus re-embedding. Backward-compatible representation learning [3] and orthogonal/linear projection bridges [4] reduce transition cost, while `FastFill` [5] prioritizes re-embedding documents according to uncertainty-based partial backfilling. Our `Track 1` **Active Hub-Query Backfill** formalizes backfill selection via query-conditioned hub mass without any relevance-label (`qrel`) leakage, achieving $\ge 2\times$ GPU budget reduction across 3/3 CQADupStack domains (`92,811` documents from one benchmark family) and passing the pooled 20% `LCB95` gate (`+2.94 pp` vs. `FastFill`, `+2.22 pp` vs. uniform; `1/3` individual domains $> +1\;\text{pp}$). (Later reassessment work in `CrossModal-Backfill`, `Topology-Gini-A`, and `Topology-Gini-B`—documented in our companion Encoder Migration preprint—further maps the exact cross-modal and corpus-topology boundary of hub-based backfill.)

### 2.2 Conformal cascades and selective routing

Model cascades route easy queries to a small, cheap model and escalate uncertain inputs to a flagship model (`FrugalGPT` [6], `RouteLLM` [7]). Without finite-sample calibration, routing thresholds drift silently under distribution shift. Angelopoulos et al.'s **Learn-Then-Test (`LTT`)** [1] frames hyperparameter selection as multiple hypothesis testing with finite-sample family-wise error control via Clopper–Pearson bounds [8]. `Track 3` applies `LTT` to multi-task LLM cascades (`overall_pass = false`, `bounded partial gain`), yielding `4.83×` throughput at `0/360` disagreement (`CP_UB95 = 0.83%`) on Task 3, `5.07×` mean throughput (`0.70×` p95 speedup) at `5/360` disagreement (`1.39%`, `CP_UB95 = 2.90%`) on Task 1, and automatic `100%` safe escalation on out-of-distribution Task 2.

### 2.3 Offloaded Mixture-of-Experts serving and direct storage I/O

Sparse MoE architectures (`OLMoE-1B-7B` [2], `Mixtral`) exceed single-GPU VRAM on consumer or edge nodes, forcing inactive expert weights to reside in host DRAM or NVMe SSD (`Pre-gated MoE` [9], `Mixtral-Offloading` [10]). Concurrent with MoE prefetching, unbuffered direct I/O (`O_DIRECT` on Linux, `FILE_FLAG_NO_BUFFERING` on Windows) prevents storage-backed AI workloads from thrashing the OS page cache. `Track 4` and `NVMe-Verify-A` isolate deterministic 1-layer lookahead + LRU caching against algebraic expert skipping (`MA2`) and quantify physical PCIe NVMe coalescing gains.

### 2.4 Knowledge distillation, 1-bit quantization, and recurrent state dynamics

In dense retrieval distillation, `MarginMSE` [11] matches teacher-student margin differences across positive/negative passage pairs, whereas on-policy self-distillation (`OPSD`) minimizes token/score KL divergence. In 1-bit quantization, Straight-Through Estimator Quantization-Aware Training (`STE-QAT`) [12] and Iterative Quantization (`ITQ`) [13] remain formidable baselines against derivative-free evolution strategies (`EGGROLL-ES`). In linear/Gated DeltaNet [14] hybrids, allowing Householder reflection steps $\beta \in (1,2)$ expands algebraic expressivity over contraction-only $\beta \in (0,1)$ [15]—yet our `Track 8` tests whether unlocking $\beta \in (1,2)$ helps when full-attention layers are already present in a hybrid backbone (`Qwen3.5-2B`).

## 3. Mathematical Formulations of Surviving and Killed Mechanisms

### 3.1 Active Hub-Query Backfill (`Track 1`)

Consider a corpus $\mathcal{D} = \{d_1, \dots, d_N\}$ indexed by legacy encoder $\phi_0 : \mathcal{D} \to \mathbb{S}^{m-1}$ migrating to target encoder $\phi_1 : \mathcal{D} \to \mathbb{S}^{m-1}$ under a fractional re-embedding budget $B = \rho N$ ($\rho \in (0, 1)$, e.g., $\rho = 0.20$). Let $\mathcal{Q}_{\mathrm{obs}}$ be an unlabeled stream of historical user queries (strictly zero `qrel` labels), and let $\mathcal{N}_k^{(0)}(q)$ be the top-$k$ candidate set retrieved under $\phi_0$ (or a lightweight bridge $\hat{\phi}_1(q)$). Define the **active hub-query priority score** of document $d \in \mathcal{D}$ by its rank-discounted query exposure mass:

$$
w_{\mathrm{hub}}(d) \;=\; \sum_{q \in \mathcal{Q}_{\mathrm{obs}}} \sum_{r=1}^{k} \frac{\mathbb{I}\!\bigl[\mathrm{rank}_0(q, d) = r\bigr]}{\log_2(r + 1)}.
$$

**Proposition 1 (Budget-Optimal Marginal Utility under Power-Law Query Exposure).** *Suppose per-document query exposure follows a Zipfian / power-law distribution $w_{\mathrm{hub}}(d_{(i)}) \propto i^{-\gamma}$ and migrating document $d$ yields expected per-query retrieval gain $\Delta_d \ge 0$ only on queries where $d$ enters the top-$k$ candidate neighborhood. Then sorting $\mathcal{D}$ in descending order of $w_{\mathrm{hub}}(d)$ maximizes the first-order lower bound on expected corpus `nDCG@10` lift per migrated GPU document whenever $\Delta_d$ is non-negatively correlated with exposure. In particular, in the continuum approximation for $\gamma \in (0, 1)$, capturing fraction $\eta \in (0, 1)$ of total exposure mass requires migration fraction $\rho \approx \eta^{1/(1-\gamma)} \ll \eta$ (a budget reduction factor of $\eta^{-\gamma/(1-\gamma)}$ relative to uniform backfill), while at the harmonic boundary $\gamma = 1$, $\rho \approx N^{\eta - 1}$ yields an even sharper $N$-dependent reduction.*

*Proof.* Under uniform random selection of fraction $\rho$, the expected captured exposure mass is linear: $\mathbb{E}[W_{\mathrm{unif}}(\rho)] = \rho \sum_{i=1}^N w_i$. Under descending hub selection, the top $B = \rho N$ documents capture $W_{\mathrm{hub}}(\rho) = \sum_{i=1}^{\rho N} w_{(i)}$. Approximating the partial sum by an integral, for $\gamma \in (0, 1)$ we have $W_{\mathrm{hub}}(\rho) / W_{\mathrm{total}} \approx (\rho N)^{1-\gamma} / N^{1-\gamma} = \rho^{1-\gamma}$, so solving $\rho^{1-\gamma} = \eta$ yields $\rho = \eta^{1/(1-\gamma)}$ and uniform-to-hub budget ratio $\eta / \rho = \eta^{-\gamma/(1-\gamma)} > 1$. At $\gamma = 1$, $W_{\mathrm{hub}}(\rho) / W_{\mathrm{total}} \approx \frac{\ln(\rho N)}{\ln N} = \eta$ implies $\rho \approx N^{\eta - 1}$ (e.g., $\rho \approx N^{-0.5}$ at $\eta = 0.50$). Whenever per-query gain $\Delta_d$ does not anti-correlate with $w_{\mathrm{hub}}(d)$ (which `Track 1` confirms empirically across 3/3 CQADupStack domains, while `CrossModal-Backfill` later identifies the flat-topology cross-modal regime where `FastFill` beats query-expected exposure!), hub-sorted backfill strictly dominates uniform selection at every $\rho \in (0,1)$. $\square$

### 3.2 Learn-Then-Test Conformal Cascade Routing (`Track 3`)

Let $f_{\mathrm{small}}$ and $f_{\mathrm{large}}$ denote the draft/small and oracle/large models, with scalar confidence score $s(x) \in [0, 1]$ produced by $f_{\mathrm{small}}(x)$ and binary disagreement loss $\ell(x) = \mathbb{I}[f_{\mathrm{small}}(x) \neq f_{\mathrm{large}}(x)]$. Given a finite grid of candidate escalation thresholds $\Lambda = \{\lambda_1 < \dots < \lambda_M\}$ and a calibration set $\{(x_i, \ell_i)\}_{i=1}^{n_{\mathrm{cal}}}$, define the empirical risk of accepting $f_{\mathrm{small}}$ whenever $s(x) \ge \lambda$:

$$
\hat{R}(\lambda) \;=\; \frac{1}{n_{\mathrm{cal}}} \sum_{i=1}^{n_{\mathrm{cal}}} \mathbb{I}\!\bigl[s(x_i) \ge \lambda \;\land\; \ell_i = 1\bigr].
$$

For each $\lambda \in \Lambda$, compute the exact Binomial one-sided p-value testing $H_0(\lambda) : R(\lambda) > \alpha$ using Clopper–Pearson bounds [8]:

$$
p(\lambda) \;=\; \sum_{k=0}^{n_{\mathrm{cal}} \hat{R}(\lambda)} \binom{n_{\mathrm{cal}}}{k} \alpha^k (1 - \alpha)^{n_{\mathrm{cal}} - k}.
$$

Applying fixed-sequence testing from highest (most conservative) threshold $\lambda_M$ downward—stopping at the first $\lambda_j$ where $p(\lambda_j) > \delta$—guarantees family-wise error control $\mathbb{P}\bigl(\exists \lambda \in \hat{\Lambda}_{\mathrm{valid}} : R(\lambda) > \alpha\bigr) \le \delta$ [1]. Crucially, on an out-of-distribution task where $f_{\mathrm{small}}$ fails calibration (Task 2 in `Track 3`), $\hat{\Lambda}_{\mathrm{valid}} = \emptyset$ and the cascade **fails closed**, routing 100% of queries to $f_{\mathrm{large}}$.

### 3.3 Why `MA2` Virtual-Expert Skipping Failed vs. 1-Layer Lookahead Prefetch (`Track 4`)

In `OLMoE-1B-7B` [2], each token routes to top-$k = 8$ of $E = 64$ experts with softmax weights $g_1 \ge g_2 \ge \dots \ge g_8$. The `MA2` virtual-expert skipping certificate proposed skipping the bottom $r$ experts whenever their worst-case spectral-norm residual satisfied:

$$
\sum_{j=9-r}^{8} g_j \, \|W_{\mathrm{down}}^{(j)}\|_2 \, \|W_{\mathrm{up}}^{(j)}\|_2 \, \|x\|_2 \;\le\; \tau_{\mathrm{skip}}.
$$

Because un-normalized SwiGLU expert operator norms $\|W_{\mathrm{down}}^{(j)}\|_2 \|W_{\mathrm{up}}^{(j)}\|_2$ are orders of magnitude larger than the actual aligned output norm $\|E_j(x)\|_2$, the Cauchy–Schwarz spectral product bound was vacuous on **100.0% of tokens (`0.0%` skips)**—whereas heuristic truncation (`naive_k4`) destroyed generation fidelity (**22.5%** rollout agreement). By contrast, because adjacent Transformer layers exhibit high residual-stream cosine alignment, predicting layer $\ell + 1$'s expert set from layer $\ell$'s hidden state (`1-layer lookahead`) plus a **25% GPU LRU cache** overlapped SSD transfer with GPU compute at **100.0% exact token parity**, cutting disk reads **56.3%** and accelerating decode **2.42×** (4.73 vs. 1.95 tok/s).

### 3.4 Unbuffered Direct NVMe Coalescing (`NVMe-Verify-A`)

When streaming layer-major `R3` KV stripes from physical PCIe NVMe SSDs, total read latency for a stripe of size $S$ partitioned into $N_{\mathrm{ops}}$ I/O requests of size $b = S / N_{\mathrm{ops}}$ follows the Hockney I/O model:

$$
T_{\mathrm{read}}(S, N_{\mathrm{ops}}) \;=\; N_{\mathrm{ops}} \cdot L_{\mathrm{submit}} + \frac{S}{B_{\mathrm{NVMe}}},
$$

where $L_{\mathrm{submit}}$ is per-request NVMe submission/completion overhead ($\sim 120\;\mu\text{s}$ under scattered synchronous 4 KiB reads) and $B_{\mathrm{NVMe}} \approx 2.80\;\text{GB/s}$ is sustained sequential bandwidth. For $S = 1\;\text{MiB}$, scattering across $N_{\mathrm{ops}} = 256$ 4 KiB reads incurs $30.608\;\text{ms}$ (98.8% submission overhead), whereas coalescing into a single 1 MiB sector-aligned `FILE_FLAG_NO_BUFFERING` read completes in **$0.449\;\text{ms}$**—a **68.15× measured speedup** with **`+0.09 MiB`** OS `SystemCache` delta versus **`+64.0 MiB`** for buffered writes.

## 4. Nine-Track Screening Suite & `NVMe-Verify-A` Empirical Scorecard

All nine screening-suite manifests executed on discrete cloud GPUs, and `NVMe-Verify-A` executed on unbuffered workstation PCIe Gen4 NVMe. Every pre-registered gate is reported without modification:

| Lane | Hardware | pre-registered protocol Verdict | Primary Measured Metric & 95% CI | Complete Technical Outcome |
|---|---|---|---|---|
| **`Track 1`** | `NVIDIA A100-80GB` | **`validated`** (`overall_pass = true`) | **+4.76 pp** vs. `FastFill` (`LCB95 +2.94 pp`); **+4.11 pp** vs. uniform (`LCB95 +2.22 pp`) at pooled 20% budget | $\ge 2\times$ GPU budget cut on **3/3 CQADupStack domains (92,811 docs, single family)**, zero qrel leakage; strict `> +1 pp` LCB95 over both baselines on **1/3 individual domains** (`0/3` kill triggers). |
| **`Track 2`** | `NVIDIA L4-24GB` | **KILL** (`below threshold`) | `0.88×` Python `mmap` QPS vs. `int8`; `129 B` (`31.75×`) recovers **92.94%** of fp32 (`0.3804` vs `0.4093`) | Ties 8-byte `RaBitQ` [16] (`0.3804`), but loses speed in Python disk `mmap`. **Productive pivot:** moved 39 KiB 1-bit index into L1/L2 RAM as `< 0.3 ms` tool router (`Paging-Check-A2`/`Paging-Check-B1`). |
| **`Track 3`** | cloud `RTX PRO 6000` | **`bounded partial gain`** (`overall_pass = false`) | Task 3: **4.83×** at **0/360 (`0.00%`, `CP_UB95 = 0.83%`)**; Task 1: **5.07×** mean (`0.70×` p95) at **5/360 (`1.39%`, `CP_UB95 = 2.90%`)**; **3.53×** mean | Automatic **100% safe fallback** (`0/360`, `CP_UB95 = 0.83%`) on OOD Task 2; failed overall gate (`mean_p95_speedup = 0.69×`, Task 1 `CP_UB95 > 2.5%`, 7/8 gates on `#62` at `237 ms`). |
| **`Track 4`** | `NVIDIA L4-24GB` | **KILL (`MA2`)** / **WIN (LRU+Lookahead)** | **2.42× decode speedup** (`4.73` vs `1.95 tok/s`), **56.3% fewer disk reads**, **100.0% parity** | Simple 25% LRU + 1-layer lookahead wins cleanly on `OLMoE-1B-7B`; `MA2` bound skips **0.0%** (`naive_k4` collapses to **22.5%** rollout agreement). |
| **`Track 5`** | cloud `RTX PRO 6000` | **KILL** (`< 1.5×` vs. `torch.compile`) | **1.19×–1.29×** vs. `torch.compile` (`< 1.5×` gate); `max_abs_err = 1.27e-7` | Fused Triton Chunked-WY beats eager recompute **24.42×** and HF+clone **4.68×**, but `torch.compile` captures almost all the win without custom kernel maintenance. |
| **`Track 6`** | cloud `RTX PRO 6000` | **KILL** (`outperformed by conventional distillation`) | **−0.87 pp** vs. `MarginMSE` (`0.6003` vs `0.6090`) | Repaired `OPSD` (`D-05` off) beats Procrustes MSE by `+1.57 pp` (`CI [+0.31, +2.84 pp]`), but loses to standard `MarginMSE`. |
| **`Track 7`** | `NVIDIA L4-24GB` | **KILL** (`matched by STE-QAT and ITQ`) | Exact tie **0.36073 vs. 0.36073** (`STE-QAT`); standalone ES `0.33543 < ITQ 0.35572` | `EGGROLL-ES` warmstart adds zero gain over `STE-QAT` at 6 s wall budget; standalone ES trails `ITQ`. |
| **`Track 8`** | `NVIDIA L4-24GB` | **KILL** (`within 5 pp of standard (0,1) DeltaNet LoRA`) | **−0.93 pp** vs. $\beta \in (0,1)$ DeltaNet LoRA (`L128..512` mean) | Crosses reflection boundary (`max_beta = 1.9922`, WikiText PPL `-14.5%`), beats attention-only LoRA (`+4.17 pp`), but ties standard $\beta \in (0,1)$ DeltaNet LoRA because 6 full-attention layers already compose with $\beta \in (0,1)$. |
| **`Track 9`** | `NVIDIA L4-24GB` | **KILL** (`< 20%` rel collateral cut) | **+1.94 pp** abs collateral cut (`CI [+1.22, +2.68 pp]`), `+1.96 pp` target acc, **2.05% rel** (`< 20%`) | `Scoped-Recurrence` passes **7/7 `S1` algebraic gates** (`1.57e-4` leak vs. `5.06e7` unconstrained explosion), but fails its 20% relative collateral threshold. |
| **`NVMe-Verify-A`** | Bare-metal workstation PCIe Gen4 NVMe | **`PASS` (`3/3` gates, `overall_pass = true`)** | **68.15×** coalescing speedup (`0.449` vs `30.608 ms`); **2.795 GB/s** unbuffered read | `FILE_FLAG_NO_BUFFERING` holds OS `SystemCache` delta to **`+0.09 MiB`** (read) / **`−0.004 MiB`** (write) vs. **`+64.0 MiB`** buffered write. |

## 5. Deep-Dive Analysis: How the Seven Honest Kills Engineered our companion paging and monitoring architectures

Falsifying seven complex hypotheses across the nine screening tracks directly prevented months of sunk-cost engineering and revealed three constructive architectural pivots:

1. **Repurposing `Track 2` from Disk `mmap` to L1/L2 RAM:** Although Python `mmap` scanning of 129-byte 1-bit angle codes ran at `0.88×` `int8` QPS on disk, its **31.75× compression** and **92.94% fp32 recall** (tying 8-byte `RaBitQ` [16]) showed that an entire 256-tool catalog fits in **16.25–39.25 KiB of L1/L2 CPU cache**. Moving that exact representation into RAM yielded the `< 0.24 ms` p99 conformal tool router that beat `defer_loading` by 4.58× TTFT in `Paging-Check-B1` (overall `regime-bounded`) and `Monitor-Check-1`.
2. **Replacing Algebraic Skipping (`MA2`) with Lookahead Prefetch + Turn Leasing:** Seeing `MA2` skip `0.0%` while 25% LRU + 1-layer lookahead hit `2.42×` at `100.0%` parity led directly to our `MoE-KV-Joint` `OLMoE-1B-7B` + `GhostKV` memory/NVMe scheduler (`+31.57%` SLO tok/s in fault bursts, `100%` expert parity).
3. **Retiring Custom Triton Maintenance (`Track 5`), `OPSD` (`Track 6`), `EGGROLL-ES` (`Track 7`), and `S5` Reflection Unlock (`Track 8`):** Confirming that `torch.compile`, `MarginMSE`, `STE-QAT`, and standard $\beta \in (0,1)$ DeltaNet LoRA match or beat exotic replacements freed compute and engineering focus for bare-metal unbuffered NVMe (`NVMe-Verify-A/B`), formal `Theorem 7`, and GPU KV-cache breakout quantization.
4. **Metric Hygiene Warning on Multiples:** We explicitly warn against conflating superficially similar headline multiples across workloads: `NVMe-Verify-A`'s **68.15×** measures contiguous 1 MiB vs. 256×4 KiB scattered NVMe I/O coalescing (`overall_pass: true`), whereas `Paging-Check-B2`'s **91.3×** measures resident KV compression (`overall_pass: false`)—neither is comparable to FP4/FP64 GEMM throughput multiples.

### 5.1 Mechanism-Level Failure Analysis of Killed Training and Kernel Lanes (`Track 5`–`Track 9`)

To ensure downstream researchers can distinguish *implementation bugs* from *structural ceilings*, we record the exact technical cause behind each remaining screening-suite kill:

- **`Track 5` (Custom Triton Chunked-WY vs. `torch.compile`):** Fusing the block-triangular WY recurrence $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$ into a single Triton kernel achieved high numerical accuracy (`max_abs_err = 1.27e-7`), a **24.42×** speedup over eager full recomputation, and a **4.68×** speedup over Hugging Face checkpoint cloning. However, PyTorch's native `torch.compile` already fused the elementwise and small-matrix memory traffic on `RTX PRO 6000 Blackwell`, compressing the custom Triton kernel's remaining advantage to **1.19×–1.29×**—strictly below the pre-registered `1.50×` maintenance-justification gate.
- **`Track 6` (Repaired `OPSD` vs. `MarginMSE`):** Even after disabling the `D-05` defect so repaired `OPSD` beat orthogonal Procrustes MSE by `+1.57 pp` (`95% CI [+0.31, +2.84 pp]`), matching teacher-student score differences directly via `MarginMSE` (`0.6090` vs. `0.6003`, `−0.87 pp`) remained strictly stronger because pairwise margin supervision preserves ranking order directly without softmax temperature sensitivity.
- **`Track 7` (`EGGROLL-ES` 1-Bit Warmstart vs. `STE-QAT` and `ITQ`):** Under an identical 6-second wall-clock budget on `L4`, gradient-based `STE-QAT` (`0.36073`) tied `STE -> EGGROLL-ES` warmstart to five decimal places (`0.36073`), while standalone derivative-free `EGGROLL-ES` (`0.33543`) trailed classical Iterative Quantization `ITQ` (`0.35572`). Zeroth-order perturbations could not improve upon a converged STE binary basis at matched wall-clock cost.
- **`Track 8` (`S5` Reflection Unlock $\beta \in (1, 2)$ on Hybrid `Qwen3.5-2B`):** Allowing DeltaNet step sizes to cross into the negative-eigenvalue Householder reflection regime (`max_beta = 1.9922`) reduced WikiText perplexity by 14.5% and beat attention-only LoRA by `+4.17 pp`, yet trailed standard contraction-only $\beta \in (0, 1)$ DeltaNet LoRA by `−0.93 pp` across `L128..512` state-tracking lengths. In a hybrid architecture containing 6 full-attention layers interleaved with 18 DeltaNet layers, full-attention layers already supply the non-monotonic state-tracking pathways that pure linear RNNs lack, eliminating the marginal value of $\beta > 1$ reflections.
- **`Track 9` (`Scoped-Recurrence` Scoped Recurrence):** `Scoped-Recurrence` satisfied **7/7 algebraic `S1` isolation gates** (`1.57e-4` cross-scope leak versus `5.06e7` explosion in unconstrained recurrence) and delivered a statistically real `+1.94 pp` absolute collateral reduction (`95% CI [+1.22, +2.68 pp]`) alongside `+1.96 pp` target accuracy—yet on the high-baseline denominator this represented only a **2.05% relative** collateral cut against its pre-registered **20% relative** gate, triggering a clean stop rule.

## 6. Limitations

1. **Compute cohort:** All nine screening-suite runs executed on discrete cloud GPUs. Only `NVMe-Verify-A` (and its companion `NVMe-Verify-B`) ran on bare-metal physical NVMe + 24 GB Ampere GPU hardware.
2. **Corpus topology and single-family scope for `Track 1`:** Active Hub-Query Backfill cleared its pooled 20% `LCB95` gate (`+2.94 pp` vs. `FastFill`, `+2.22 pp` vs. uniform) and `>= 2×` budget cut across 3/3 CQADupStack domains (`92,811` documents, a single retrieval benchmark family), while clearing the strict per-domain `> +1 pp` LCB95 over both baselines on `1/3` individual domains. Subsequent cross-modal reassessment (`CrossModal-Backfill`, Flickr8K DINOv2-to-MiniLM) and 7-corpus topology tests (`Topology-Gini-A`, `Topology-Gini-B`) showed that `FastFill` beats query-expected exposure on flat-topology cross-modal corpora—requiring topology awareness before deploying hub backfill universally.
3. **Failed overall gate and tail latency on `Track 3`:** Conformal cascade routing failed its overall gate (`overall_pass = false`, `bounded partial gain`): Task 3 hit `4.83×` at `0/360` disagreement (`CP_UB95 = 0.83%`) and OOD Task 2 failed closed at `100%` fallback (`0/360`), but Task 1 incurred `5/360` disagreements (`1.39%`, `CP_UB95 = 2.90% > 2.5%` gate) with `0.70×` p95 speedup despite `5.07×` mean throughput, mean throughput across all three tasks was `3.53×` (`< 5×` gate), and Bundle `#62` cleared 7/8 gates (`237 ms` batch latency).
4. **Pure-Python overhead in `Track 2`:** A compiled C++/SIMD 1-bit popcount kernel over aligned NVMe blocks could invert `Track 2`'s `0.88×` Python `mmap` result, though in-RAM `1B1B` routing already solves our primary sub-millisecond tool-catalog target.

## 7. Conclusion

Pre-registered kill gates turn negative results into high-leverage engineering assets. Across the Nine-Track Screening Suite and bare-metal `NVMe-Verify-A`, **Active Hub-Query Backfill** ($\ge 2\times$ migration budget cut across 3/3 CQADupStack domains, +4.76 pp pooled over `FastFill`, 1/3 per-domain `> +1 pp` LCB95), **Learn-Then-Test Conformal Cascade Routing** (`bounded partial gain`, `overall_pass = false`: 4.83× at 0/360 on Task 3, 5.07× mean / 0.70× p95 at 5/360 on Task 1, 100% safe OOD fallback on Task 2), **25% LRU + 1-Layer Lookahead MoE Prefetching** (2.42× decode speedup, 56.3% fewer disk reads, 100% parity), and **Sector-Aligned Unbuffered NVMe Coalescing** (68.15× speedup, 2.80 GB/s, +0.09 MiB OS cache delta) survived rigorous testing—while seven complex hypotheses across the nine lanes were cleanly falsified and archived with full SHA-256 receipts.

## Availability

This manuscript (`manuscript.md`), its typeset PDF (`paper.pdf`), BibTeX citation record (`citation.bib`), and the structured quantitative summary tables (`results/RESULTS.md` and JSON summary) are openly archived under the Apache-2.0 License in the USAXSI Public Research repository (https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-12-01_lattice-paging-and-neutralization) and on the canonical USA Nexus Super Intelligence research portal (https://usaxsi.com/research/papers/active-storage-and-falsification/). Internal exploratory runner scripts and historical intermediate working snapshots not required to inspect the reported specifications and summary metrics are omitted from this public archive.

## 9. Ethics

Publishing negative results under pre-registered kill gates directly mitigates survivorship bias and wasted GPU energy in applied AI research. All benchmarks used public open-weight models (`OLMoE-1B-7B`, `Qwen3.5-2B`, public BEIR retrieval corpora) with zero private user data, zero qrel leakage, and explicit hardware provenance labeling.

## 10. References

1. Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., & Lei, L. (2025). Learn then test: Calibrating predictive algorithms to achieve risk control. *Annals of Applied Statistics, 19*(2), 1641–1662. <https://arxiv.org/abs/2110.01052>
2. Muennighoff, N., Soldaini, L., Groeneveld, D., Lo, K., Morrison, J., Min, S., Shi, W., Walsh, P., Tafjord, O., Lambert, N., Gu, Y., Arora, S., Bhagia, A., Schwenk, D., Wadden, D., Wettig, A., Hui, B., Dettmers, T., Kiela, D., Farhadi, A., Smith, N. A., Koh, P. W., Singh, A., & Hajishirzi, H. (2024). OLMoE: Open mixture-of-experts language models. *arXiv preprint arXiv:2409.02060*. <https://arxiv.org/abs/2409.02060>
3. Shen, Y., Xiong, Y., Xia, W., & Soatto, S. (2020). Towards backward-compatible representation learning. In *Proceedings of CVPR 2020* (pp. 6368–6377). <https://arxiv.org/abs/2003.11942>
4. Schönemann, P. H. (1966). A generalized solution of the orthogonal Procrustes problem. *Psychometrika, 31*(1), 1–10. <https://doi.org/10.1007/BF02289451>
5. Jaeckle, F., Faghri, F., Farhadi, A., Tuzel, O., & Pouransari, H. (2023). FastFill: Efficient compatible model update. In *Proceedings of ICCV 2023* (`arXiv:2303.04766`). <https://arxiv.org/abs/2303.04766>
6. Chen, L., Zaharia, M., & Zou, J. (2023). FrugalGPT: How to use large language models while reducing cost and improving performance. *arXiv preprint arXiv:2305.05176*. <https://arxiv.org/abs/2305.05176>
7. Ong, I., Almahairi, A., Wu, V., Chiang, W.-L., Wu, T., Gonzalez, J. E., Kadous, M. W., & Stoica, I. (2024). RouteLLM: Learning to route LLMs with preference data. *arXiv preprint arXiv:2406.18665*. <https://arxiv.org/abs/2406.18665>
8. Clopper, C. J., & Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika, 26*(4), 404–413. <https://doi.org/10.1093/biomet/26.4.404>
9. Hwang, R., Wei, J., Cao, S., Hwang, C., Tang, X., Cao, T., & Yang, M. (2024). Pre-gated MoE: An algorithm-system co-design for fast and scalable mixture-of-expert inference. In *Proceedings of ISCA 2024*. <https://arxiv.org/abs/2308.12066>
10. Eliseev, A., & Mazur, D. (2023). Fast inference of mixture-of-experts language models with offloading. *arXiv preprint arXiv:2312.17238*. <https://arxiv.org/abs/2312.17238>
11. Hofstätter, S., Althammer, S., Schröder, M., Sertkan, M., & Hanbury, A. (2020). Improving efficient neural ranking models with cross-architecture knowledge distillation. *arXiv preprint arXiv:2010.02666*. <https://arxiv.org/abs/2010.02666>
12. Bengio, Y., Léonard, N., & Courville, A. (2013). Estimating or propagating gradients through stochastic neurons for conditional computation. *arXiv preprint arXiv:1308.3432*. <https://arxiv.org/abs/1308.3432>
13. Gong, Y., Lazebnik, S., Gordo, A., & Perronnin, F. (2013). Iterative quantization: A Procrustean approach to learning binary codes for large-scale image retrieval. *IEEE TPAMI, 35*(12), 2916–2929. <https://doi.org/10.1109/TPAMI.2012.193>
14. Yang, S., Kautz, J., & Hatamizadeh, A. (2024). Gated Delta Networks: Improving Mamba2 with delta rule. *arXiv preprint arXiv:2412.06464*. <https://arxiv.org/abs/2412.06464>
15. Grazzi, R., Siems, J., Zela, A., Franke, J. K., Hutter, F., & Pontil, M. (2024). Unlocking state-tracking in linear RNNs through negative eigenvalues. *arXiv preprint arXiv:2411.12537*. <https://arxiv.org/abs/2411.12537>
16. Gao, J., & Long, C. (2024). RaBitQ: Quantizing high-dimensional vectors with a theoretical error bound for approximate nearest neighbor search. *Proceedings of the ACM on Management of Data (SIGMOD 2024), 2*(3), 1–27. <https://arxiv.org/abs/2405.12497>
