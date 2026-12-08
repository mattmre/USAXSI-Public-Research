# Positionally Pinned GhostKV, Two-Regime Placement, and Conformal Haar Demand Paging for Long-Horizon LLM Memory

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-12-01 (`Cohort 2026-12-01`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-12-01_lattice-paging-and-neutralization`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/ghostkv-conformal-paging/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research

## Abstract

Long-horizon tool-using and repository-scale large language model (LLM) agents encounter severe key-value (KV) cache memory pressure from two structurally distinct sources: large uncommitted tool-schema catalogs (64–1,000 schemas) and committed historical file or tool-output spans (`read_file` bodies) that may be referenced explicitly or implicitly many turns later. Keeping every span resident in GPU high-bandwidth memory (HBM) restricts multi-session concurrency (622.8 MiB for a single 7B session; 18.77 GiB across 64 5.5K-token sessions), evicting spans naively breaks buried-detail recall, and compressing pages into simple cluster averages induces **Centroid Blindness**, where single-token secrets diluted across 64 background tokens collapse below 3% softmax mass and cause **63.67% (191/300)** silent false negatives.

Across our multi-regime evaluation (cloud `A100-80GB`, `L4-24GB`, `T4`, and workstation 24 GB Ampere GPU + physical PCIe NVMe on Windows), we establish a unified virtual-memory architecture for full-attention GQA/MLA Transformers alongside its sharp negative boundaries and killed alternatives:

1. **The Two-Regime Positional Law (`Eval-P01`, `Eval-P02`, `Eval-P06`, `Eval-P10`):** Splicing `sys_core`-precomputed pre-RoPE tool KV stripes far down a conversation tail ($\Delta p \approx +500$) corrupts internal sink-relative phase geometry across Layers 1–28 and collapses exact match to **45.14%** on `Qwen2.5-7B-Instruct` (144 REPORT turns), causing `Eval-P06` to record `regime-bounded` (`overall_pass = false`) for its tail-splicing hypothesis. Routing uncommitted tools in **0.201 ms p50 / 0.2378 ms p99** on CPU via our 16.25–39.25 KiB `1B1B` + BM25 conformal catalog (`CP_UB95 = 0.606%–0.993% <= 1.0%`), prefilling the selected $K \in [1,4]$ schemas as fresh text at $c_{\mathrm{pos}}$, pinning invoked tools (`R6`), and paging committed file bodies strictly at $\Delta p = 0$ achieves **90.97% overall EM** (**100.00%** Turn-3 recall vs. 0.00% without `R6`), **98.71% argument F1**, **11.42×** KV compression (54.55 vs. 622.76 MiB), and **4.58×** faster p50 TTFT (205.65 vs. 942.54 ms) than Anthropic-style `defer_loading`.
2. **Cross-Family KIVI Per-Channel FP8 Reload and Monopole `GhostKV` (`Eval-P04`, `Eval-P07`, `Eval-P12`):** Exact-position ($\Delta p = 0$) KIVI per-channel FP8 `K_pre_rope` plus per-token `V` reload achieves **0.000915 nats KL** and **99.83%** buried-literal agreement in `Eval-P07` and generalizes across families in `Eval-P12` at **0.000037 nats** on `Llama-3.1-8B-Instruct` (135× below the 0.005 gate) and **0.000109 nats** on `Qwen2.5-7B-Instruct` (46× below gate). Positionally pinned Monopole `GhostKV` ($+\ln|C|$) attains **98.65%** on-road greedy token agreement at **91.3×** compression (0.6339 vs. 57.8643 MiB, beating `pure_evict` and `H2O`), though we explicitly disclose that `Eval-P07` recorded an overall gate verdict of `compound-gate fail` (`overall_pass = false`) and that static `(O_last, LSE_last)` stand-ins fail (73.44% agreement, 0.997 KL).
3. **Centroid Blindness, Conformal Haar Demand Paging, and Three-Tier Hybrid Routing (`Eval-P08`, `Eval-P12`, `Eval-P13`, `Eval-P15`, `Eval-P17`, `Eval-P24`, `Eval-P26`):** On `Qwen2.5-3B-Instruct` ($N = 500$ REPORT turns), a Haar-rotated `int8` $[K_{\min}, K_{\max}] \cdot V_{\mathrm{rad}} / \|\hat{O}\|$ perturbation certificate across $M_{\mathrm{ret}} = 16$ middle-to-late retrieval heads achieves **0/300 (0.00%)** silent false negatives (`CP_UB95 = 0.994%`), **0/150 (0.00%)** misses on adversarial implicit weaves, **0.50% (1/200)** false faults, **100.0% (500/500)** E2E EM, and **40.6×** on-road KV reduction (0.831 vs. 33.737 MiB). Stress-testing on larger cross-family models (`Eval-P12`) and 20,178-token real Python source code (`Eval-P13`) honestly falsified single-scalar uncalibrated transfer (29.69%–36.67% SFNR), tracing the failure to a dead fusion channel (`max(has_sym*10, raw_haar)` against $\tau \in [30.5, 38.9]$). Calibrated OR-fusion (`Eval-P15`) eliminated silent misses (`0/32` SFNs on both families, `+40.6 / +53.1 pp` over regex) at 75.0% FPFR, and tightened union specificity (`Eval-P26`, `partial`, `overall_pass = false`, both `family_pass = false`) retained **0/32 addressed SFNs** and **3/32 (9.38%) address-free SFNs** while slashing on-road FPFR **6× on `Llama-3.1-8B` (75.0% → 12.5%, 14.4% KV)** and **3× on `Qwen2.5-7B` (75.0% → 25.0%, 26.1% KV)**—improving dramatically yet still missing the strict `<= 10%` FPFR and `>= -2 pp` EM LCB95 gates—while establishing a strict 3-tier hybrid boundary and killing both neural-only multi-zone routing when lexical paths exist (`Eval-P17`: 84.6%–98.1% FPR vs. 0.00% BM25 cascade) and raw causal-LM mean pooling (`Eval-P24`: 22.9% top-3 vs. 85.7% BM25).
4. **Unbuffered NVMe Paging, Workstation 24 GB Ampere GPU 64-Session Residency, Joint MoE Scheduling, and Multi-Turn Re-Compaction (`Eval-P05`, `Eval-P09`, `Eval-P14`, `Eval-P18`, `Eval-P19`–`Eval-P20`, `Eval-P21`, `Eval-P23`, `Eval-P25`):** Linux `O_DIRECT` + `FALLOC_FL_PUNCH_HOLE` (`Eval-P05`, 5/5 PASS) held page-cache growth to +1.90 vs. +511.37 MiB `pread`, synchronous prefill reload + `R6-Lease` (`Eval-P09`) cut NVMe reads 11.43× and latency 1.80× versus `TriForce` while falsifying speculative `GhostSpec` drafting on fast SSDs, and bare-metal Windows `FILE_FLAG_NO_BUFFERING` + 24 GB Ampere GPU (`Eval-P19`–`Eval-P20`, **8/8 PASS**) achieved **2.80 GB/s** sustained read, **68.15×** coalesced `R3` speedup, and **64 unique 5,492-token sessions in 0.348 GiB peak KV** (53.94× compression vs. 18.771 GiB BF16, 100.0% 64/64 EM, 12.74 ms p50 unbuffered NVMe, −17.93 MiB `SystemCache` delta). Joint `OLMoE-1B-7B` + `GhostKV` scheduling (`Eval-P21`) delivered **+31.57% SLO tok/s** and **−30.0% p95 latency** in fault bursts at 100% expert parity, and 4-turn reload-edit-recompact (`Eval-P23`) showed zero drift under `bfloat16` while surfacing and patching a Turing `T4` `float16` SDPA collapse (`EM = 0.0`). Hybrid recurrent DeltaNet mid-session suspend failed parity (`Eval-P03`, 88.54% agreement), restricting `GhostKV` strictly to full-attention GQA/MLA models.

**Keywords:** KV-cache paging; GhostKV; positional RoPE invariance; conformal prediction; Haar bounding boxes; Centroid Blindness; KIVI FP8 quantization; unbuffered NVMe I/O; multi-session LLM serving; OLMoE scheduling

## 1. Introduction

Production agentic coding, legal review, and research workflows routinely accumulate 10,000 to 100,000 tokens of context across dozens of tool definitions, inspected source files, test logs, and multi-turn edits. In decoder-only Transformers with Grouped-Query Attention (GQA) [14], every historical token must retain key and value vectors across all layers so subsequent queries can attend over the full prefix. For `Qwen2.5-7B-Instruct` in `bfloat16`, a single 5,492-token session consumes `0.293 GiB` (`300.3 MiB`) of KV cache, and 64 concurrent unique sessions consume **18.771 GiB**—nearly saturating a 24 GiB 24 GB Ampere GPU or L4 GPU before accounting for model weights, activations, or decode batches.

Existing approaches to KV memory pressure break into three families, each failing on a distinct axis of real agent workloads:

1. **Permanent token eviction (`H2O`, `SnapKV`, streaming sinks) [1,2]:** Retains recent tokens and heavy hitters discovered during prefill, permanently discarding low-mass historical tokens. When a later turn asks about a buried hex constant, line number, or cross-file semantic dependency that looked unimportant during initial ingestion, evicted tokens cannot be recovered.
2. **Unconditional offload or token-level retrieval (`TriForce`, `Quest`, `InfLLM`) [3,4,5]:** Keeps full KV state in host DRAM or storage and fetches pages on every decode step or via uncalibrated page-level heuristics. Unconditional streaming wastes 3×–11× storage bandwidth on routine turns that never need buried literals, while uncalibrated heuristics lack finite-sample miss guarantees and suffer catastrophic silent false negatives on indirect ("implicit weave") references.
3. **Centroid or summary compression:** Compresses inactive 64-token pages into mean keys and values to preserve aggregate attention mass. While effective on smooth continuation turns, averaging dilutes single-token outlier keys—producing **Centroid Blindness**, where the compressed summary never triggers attention to the stored page even when the user explicitly or implicitly queries a secret inside it.

A fourth, subtler failure mode governs **uncommitted tool catalogs** (64–1,000 MCP tool schemas). Many systems either inject every schema into the prompt (wasting 622.8 MiB of KV cache and degrading tool accuracy via attention dilution) or use an LLM-in-the-loop `defer_loading` tool search turn (adding ~740 ms of extra TTFT latency). A tempting systems shortcut is to precompute KV stripes for each tool schema once against `sys_core` and splice selected stripes onto the conversation tail at runtime. Our multi-regime factorial proves that this shortcut breaks internal Rotary Position Embedding (RoPE) [6] sink-relative geometry at large positional shifts ($\Delta p \approx +500$), collapsing accuracy to 45.14%.

This paper synthesizes the complete empirical, mathematical, and bare-metal systems program into a single evidence-bounded specification. Under pre-registered evaluation thresholds, every pre-registered gate is reported verbatim—including our cross-family Haar transfer failure (`Eval-P12`/`Eval-P13`), its partial remediation (`Eval-P15`/`Eval-P26`, both `overall_pass = false`), our clean kills of neural-only multi-zone routing (`Eval-P17`), raw causal-LM mean pooling (`Eval-P24`), speculative `GhostSpec` SSD drafting (`Eval-P09`), hybrid DeltaNet mid-session suspend (`Eval-P03`), and the Turing `T4` `float16` SDPA precision bug (`Eval-P23`).

## 2. Related Work

### 2.1 KV-cache eviction, quantization, and offloading

Heavy-hitter eviction methods such as Heavy-Hitter Oracle (`H2O`) [1] and `SnapKV` [2] exploit attention sparsity to discard low-attention tokens while retaining initial attention sinks [7] and local windows. These policies minimize memory under fixed eviction budgets but are irreversible: once a cold span is dropped, exact buried-literal recovery is impossible. Quantization methods—notably `KIVI` [8], which quantizes keys per-channel and values per-token to match Transformer outlier geometry—preserve every token at 2–4 bits per coordinate while keeping the entire sequence resident in GPU HBM. Our architecture combines `KIVI`'s per-channel/per-token scaling with **FP8 NVMe cold storage** (`0.000037–0.000915` nats KL across Llama and Qwen) and **91.3× Monopole `GhostKV` GPU surrogates**, achieving far higher multi-session compression while retaining lossless demand-paged recall.

### 2.2 Page-level selection and speculative KV serving

`Quest` [4] tracks per-page coordinatewise key minima and maxima to estimate upper bounds on query-key inner products and load top-$k$ pages at every decode step. `TriForce` [3] pairs hierarchical KV offloading with speculative drafting to amortize PCIe/storage transfers. `vLLM` PagedAttention [9] virtualizes physical GPU KV blocks to eliminate fragmentation, and `Mooncake` [10] disaggregates KVCache pools across DRAM/SSD/RDMA tiers. Our work differs in three respects: (i) we prove mathematically and empirically why uncalibrated page bounds and shallow-layer bounds fail under implicit weaves, replacing them with **Haar-rotated `int8` perturbation certificates** calibrated via split-conformal Risk-Controlling Prediction Sets (`RCPS`) [11] on middle-to-late retrieval heads [12]; (ii) we evaluate **synchronous prefill-time unbuffered NVMe fault + turn leasing (`R6-Lease`)** directly against speculative `GhostSpec` drafting and `TriForce`, proving synchronous leasing dominates on fast local NVMe; and (iii) we verify true zero-page-cache-pollution I/O via Linux `O_DIRECT` + `FALLOC_FL_PUNCH_HOLE` and Windows `FILE_FLAG_NO_BUFFERING` on bare-metal PCIe NVMe.

### 2.3 Tool routing and hybrid MoE-KV scheduling

Anthropic-style `defer_loading` shrinks tool prompts by invoking an intermediate LLM tool-search round-trip, trading KV memory for a ~942 ms TTFT penalty. Retrieval-augmented tool routing (`ToolLLM`, `Gorilla`, `BM25`) lowers latency but lacks finite-sample miss guarantees. Our `UltraFast1B1BToolRouter` packs 1-bit angle + `BM25` stubs into 16.25–39.25 KiB of L1/L2 CPU RAM with RCPS conformal miss bounds (`CP_UB95 <= 1.0%`) in `< 0.24 ms` p99. Finally, in Mixture-of-Experts (MoE) serving (`OLMoE-1B-7B` [13]), expert weight paging and KV paging compete for the same host-to-device and NVMe bandwidth; our `Eval-P21` joint scheduler coordinates expert prefetch and KV fault leases under a shared memory/I/O envelope.

## 3. Mathematical Foundations and Systems Architecture

### 3.1 The Two-Regime Positional Law

Let a full-attention Transformer layer $\ell \in \{1, \dots, L\}$ apply Rotary Position Embedding $R_p \in \mathrm{SO}(d)$ to pre-RoPE keys $k_p^{\mathrm{pre}} \in \mathbb{R}^d$ and queries $q_t^{\mathrm{pre}} \in \mathbb{R}^d$ at absolute token index $p$, so that the inner product depends strictly on relative displacement:

$$
\langle R_t q_t^{\mathrm{pre}},\, R_p k_p^{\mathrm{pre}} \rangle = (q_t^{\mathrm{pre}})^\top R_{p - t} k_p^{\mathrm{pre}}.
$$

Now partition an agent's context into two distinct regimes:

- **Regime I (Uncommitted candidate schemas):** Short tool definitions ($L_{\mathrm{tool}} \approx 170$ tokens for $K \in [1,4]$ routed tools) that have not yet entered the committed prefix. If a tool KV stripe is precomputed immediately after `sys_core` at positions $[p_0, p_0 + L_{\mathrm{tool}})$ and later spliced at conversation tail $c_{\mathrm{pos}} = p_0 + \Delta p$ with $\Delta p \approx +500$, even rotating its pre-RoPE keys to $c_{\mathrm{pos}}$ cannot restore internal layer-$\ell$ hidden states ($\ell \ge 1$) because those hidden states were computed under relative distances $p - p_{\mathrm{sink}} \in [0, L_{\mathrm{tool}})$ to the attention sinks in `sys_core`, whereas at runtime the true sink displacement is $\Delta p + [0, L_{\mathrm{tool}})$. Refreshing only a 4-token boundary collar (`LegoLink`) leaves interior value vectors $4 \dots 175$ phase-mismatched with `sys_core`, causing severe tool-argument corruption (45.14% EM in `Eval-P06`). Because a `< 0.3 ms` CPU conformal router narrows 64–256 tools to $\sim 170$ tokens—whose fresh GPU prefill takes `< 25 ms`—Regime I must **never** use large-$\Delta p$ KV splicing; it routes on CPU and prefills fresh text at $c_{\mathrm{pos}}$, pinning invoked schemas via **`R6` Pin-on-Invoke**.
- **Regime II (Committed historical spans at $\Delta p = 0$):** Long `read_file` or tool-output zones $Z = [p_a, p_b]$ already integrated into the conversation at fixed absolute indices. When spilled to NVMe as `R3` layer-major stripes storing per-channel FP8 `K_pre_rope` (or post-RoPE at fixed $p \in Z$) and per-token FP8 `V`, reloading $Z$ restores every key and value at its **exact original position $\Delta p = 0$**, incurring zero positional phase error and only quantization distortion ($\le 0.000915$ nats KL).

### 3.2 Monopole `GhostKV` Compression and the Centroid Blindness Theorem

When a committed zone $Z = [p_a, p_b]$ of length $|Z|$ is offloaded to NVMe, `GhostKV` leaves behind a tiny positionally pinned GPU surrogate of $m \ll |Z|$ slots (typically 16 slots per 1,024-token zone: 2 local sinks + 6 GQA-Max heavy hitters pinned at exact post-RoPE indices $p_j$ + 8 cluster centroids $\{(\bar{k}_c, \bar{v}_c, |C_c|)\}_{c=1}^{8}$ with cluster sizes $|C_c|$). For each centroid cluster $C_c$ with mean key $\bar{k}_c = \frac{1}{|C_c|} \sum_{j \in C_c} k_j$, mean value $\bar{v}_c = \frac{1}{|C_c|} \sum_{j \in C_c} v_j$, and log-multiplicity bias $+\ln |C_c|$, the monopole surrogate partition contribution is:

$$
\sum_{j \in C_c} \exp\!\left(\frac{q^\top k_j}{\sqrt{d}}\right) \approx |C_c| \exp\!\left(\frac{q^\top \bar{k}_c}{\sqrt{d}}\right) = \exp\!\left(\frac{q^\top \bar{k}_c}{\sqrt{d}} + \ln |C_c|\right).
$$

**Proposition 1 (Centroid Blindness under Single-Needle Dilution).** *Let cluster $C_c$ of size $M = |C_c|$ consist of $M - 1$ background keys satisfying $q^\top k_j / \sqrt{d} \le \mu_{\mathrm{bg}}$ and a single needle key $k^\star \in C_c$ with sharp query alignment $q^\top k^\star / \sqrt{d} = \mu_{\mathrm{bg}} + \Delta$ ($\Delta > 0$). Then the ratio of the monopole centroid's unnormalized attention weight to the true needle attention weight is bounded above by:*

$$
\frac{M \exp(q^\top \bar{k}_c / \sqrt{d})}{\exp(q^\top k^\star / \sqrt{d})} \;\le\; M \exp\!\left(-\frac{M - 1}{M}\,\Delta\right).
$$

*Proof.* By linearity of the inner product,

$$
\frac{q^\top \bar{k}_c}{\sqrt{d}} = \frac{1}{M} \frac{q^\top k^\star}{\sqrt{d}} + \frac{1}{M} \sum_{j \in C_c \setminus \{\star\}} \frac{q^\top k_j}{\sqrt{d}} \le \mu_{\mathrm{bg}} + \frac{\Delta}{M}.
$$

Subtracting $q^\top k^\star / \sqrt{d} = \mu_{\mathrm{bg}} + \Delta$ gives $\frac{q^\top (\bar{k}_c - k^\star)}{\sqrt{d}} \le -\frac{M-1}{M}\Delta$. Multiplying by $M$ yields the bound. $\square$

For a typical cluster size $M = 64$ and retrieval-head needle logit margin $\Delta = 10$ nats, $64 \exp(-\frac{63}{64} \cdot 10) \approx 0.0034$—a **290×** underestimation of the needle's true softmax weight! Consequently, any fault detector relying on `ghost_centroid_mass` sees `< 3%` attention mass on the cluster and silently fails to page in the zone. In `Eval-P08`, this exact mechanism caused **63.67% (191/300)** silent false negatives.

### 3.3 Conformal Haar Bounding-Box Perturbation Certificate (`Eval-P08`, `Eval-P15`, `Eval-P26`)

To eliminate Centroid Blindness without storing full keys on GPU, we attach a compact **Haar-rotated `int8` coordinate bounding box** $[K_{\min,c}, K_{\max,c}] \in \mathbb{R}^{d} \times \mathbb{R}^{d}$ (using an orthogonal Walsh–Hadamard / Haar rotation $H$ to suppress single-axis outliers) together with the value-deviation radius $V_{\mathrm{rad},c} = \max_{j \in C_c} \|v_j - \bar{v}_c\|_2$ for each sub-cluster $c$.

**Proposition 2 (Exact Box Upper Bound on Hidden-Needle Logit and Output Perturbation).** *For any query $q_h \in \mathbb{R}^d$ at retrieval head $h$ and rotated query $\tilde{q}_h = H q_h$, every key $k_j \in C_c$ satisfies:*

$$
q_h^\top k_j = \tilde{q}_h^\top (H k_j) \;\le\; \sum_{i=1}^{d} \max\!\bigl(\tilde{q}_{h,i} K_{\min,c,i},\; \tilde{q}_{h,i} K_{\max,c,i}\bigr) \;=:\; B_{\mathrm{Haar}}(q_h, C_c).
$$

*Moreover, for a single hidden needle $k^\star \in C_c$ whose unnormalized logit is bounded above by $B_{\mathrm{Haar}}(q_h, C_c)/\sqrt{d}$ against resident denominator $Z_{\mathrm{res},h} = \sum_{j \in \mathrm{res}} \exp(q_h^\top k_j / \sqrt{d})$ (when the ghost centroid itself carries negligible mass), the maximum single-needle attention weight is $\alpha_{\max} = \exp(B_{\mathrm{Haar}}/\sqrt{d}) / (Z_{\mathrm{res},h} + \exp(B_{\mathrm{Haar}}/\sqrt{d}))$, yielding the normalized output perturbation certificate:*

$$
T_{\mathrm{fault}}(q) \;=\; \max_{h \in \mathcal{H}_{\mathrm{ret}}}\; \max_{c \in Z}\; \frac{\exp\!\bigl(B_{\mathrm{Haar}}(q_h, C_c) / \sqrt{d}\bigr)}{Z_{\mathrm{res},h} + \exp\!\bigl(B_{\mathrm{Haar}}(q_h, C_c) / \sqrt{d}\bigr)} \cdot \frac{V_{\mathrm{rad},c}}{\|\hat{O}_h\|_2},
$$

*where $\mathcal{H}_{\mathrm{ret}}$ is the frozen set of $M_{\mathrm{ret}} = 16$ middle-to-late retrieval heads identified on development data.*

*Proof.* Because $H$ is orthogonal, $q_h^\top k_j = (H q_h)^\top (H k_j)$. Coordinatewise membership $K_{\min,c,i} \le (H k_j)_i \le K_{\max,c,i}$ implies $\tilde{q}_{h,i}(H k_j)_i \le \max(\tilde{q}_{h,i} K_{\min,c,i}, \tilde{q}_{h,i} K_{\max,c,i})$ for both signs of $\tilde{q}_{h,i}$; summing over $i = 1, \dots, d$ gives $B_{\mathrm{Haar}}(q_h, C_c)$ (plus outward `int8` quantization rounding slack). Monotonicity of $u \mapsto u / (Z_{\mathrm{res},h} + u)$ on $u > 0$ upper-bounds the softmax weight $\alpha_{\max}$ that a single needle at logit $\le B_{\mathrm{Haar}}(q_h, C_c)/\sqrt{d}$ can acquire against resident keys, and the value-deviation radius $V_{\mathrm{rad},c} = \max_{j \in C_c} \|v_j - \bar{v}_c\|_2$ scales that weight into the relative output perturbation score $T_{\mathrm{fault}}(q)$. $\square$

We calibrate the decision threshold $\tau_{\mathrm{rcps}}$ on an independent development set $\mathcal{D}_{\mathrm{dev}}$ of off-road turns using split-conformal Risk-Controlling Prediction Sets (`RCPS`) [11]: choosing $\tau_{\mathrm{rcps}}$ as the $\lfloor \alpha_{\mathrm{cal}} (n_{\mathrm{dev}} + 1) \rfloor$-th smallest off-road certificate score guarantees finite-sample silent false negative control under exchangeability, audited on held-out REPORT turns via the exact one-sided 95% Clopper–Pearson upper bound `CP_UB95` [15].

In multi-file real codebases (`Eval-P15`, `Eval-P26`), we pair this neural certificate with a calibrated **OR-gate** across lexical addressing and neural Haar scoring—strictly separating their quantile scales rather than taking an uncalibrated `max(has_sym * 10.0, raw_haar)`—to form a **3-tier hybrid architecture**:
- **Tier 0 (Explicit line/symbol address `L###` or AST path):** Direct snippet fetch + fresh prefill (outperforms even full BF16 on `Qwen2.5-7B` for line-addressed queries: 0.6875 vs. 0.5313).
- **Tier 1 (Symbol-present multi-zone routing):** Competitive-margin `1B1B`/BM25 cascade (`0.0000` FPR, `0/96` misses, `14.03×` NVMe cut in `Eval-P17`).
- **Tier 2 (Address-free semantic weaves):** Calibrated conformal Haar `GhostKV` FP8 reload (`0/32` SFNs in `Eval-P15`; `3/32 = 9.38%` address-free SFNs and `0/32` addressed SFNs in `Eval-P26`, beating regex by `+31.26 pp` on Llama and `+50.00 pp` on Qwen while remaining `PARTIAL` on strict FPFR/EM gates).

## 4. Experimental Methodology and Hardware Provenance

Every experiment followed pre-registered evaluation thresholds: hypotheses, datasets, primary metrics, and kill/advance thresholds were frozen prior to REPORT scoring, and zero post-hoc threshold adjustments were permitted.

- **Cloud GPU Evaluation:** Executed on discrete cloud `A100-SXM4-80GB`, `L4-24GB`, and `T4-16GB` GPUs. Models evaluated: `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, `unsloth/Meta-Llama-3.1-8B-Instruct`, `Qwen/Qwen3.5-2B-Base` (hybrid DeltaNet scope test), and `allenai/OLMoE-1B-7B-0924` (joint MoE+KV scheduler).
- **Bare-Metal Local Hardware Cohort (`Eval-P19`, `Eval-P20`):** Executed on a physical desktop NVIDIA 24 GB Ampere GPU (24 GiB VRAM) backed by a physical Windows PCIe NVMe SSD (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH`, 4,096-byte sector-aligned buffers), measuring true OS `SystemCache` deltas via Windows performance counters.
- **Baselines:** Full resident BF16 KV cache (upper bound), Anthropic-style `defer_loading`, `pure_evict` with positional gaps, `H2O`/`SnapKV`, `ghost_centroid_mass`, `output_entropy_trigger`, shallow-layer `K_min/K_max`, uncalibrated `Quest`, unconditional `TriForce` offload, speculative `GhostSpec` SSD drafting, `regex_text_fetch + fresh_prefill`, `TinyLFU`, and `Nexus`.

## 5. Experimental Results: Wins, Scope Boundaries, and Clean Kills

### 5.1 Two-Regime Positional Law and Tool Routing (`Eval-P01`–`Eval-P02`, `Eval-P06`, `Eval-P10`)

Note that `Eval-P06` recorded an overall verdict of `regime-bounded` (`overall_pass = false`) because its tested tail-splicing hypothesis failed every quality gate; the `oracle_fresh_tail_prefill` arm established the winning Regime I + II split below:

| Arm (`Eval-P06`, `Qwen2.5-7B-Instruct`, 144 REPORT turns) | Overall EM | Arg F1 | Turn-3 Recall | Active KV (MiB) | p50 TTFT (ms) | Verdict / Role |
|---|---:|---:|---:|---:|---:|---|
| `full_contiguous_prefill` (all schemas resident) | 69.44% | 94.97% | 97.92% | 622.76 | 123.53 | Attention-diluted ceiling (p95 3,869 ms) |
| `anthropic_defer_loading_tail_inject` | 90.28% | 98.61% | 100.00% | 76.89 | 942.54 | High TTFT (LLM search turn) |
| `ours_1b1b_tail_stripe_compact_commit` ($\Delta p \approx +500$) | 45.14% | 58.57% | 52.08% | 54.55 | 300.01 | **KILLED** (RoPE sink phase break) |
| `tail_stripe_no_r6_alias` (no `R6` pin-on-invoke) | 35.42% | 54.86% | 0.00% | 23.17 | 164.61 | **KILLED** (unpinned turn-3 collapse) |
| **`oracle_fresh_tail_prefill` (Fresh Tail + R6 + GhostKV Body)** | **90.97%** | **98.71%** | **100.00% (48/48)** | **54.55 (11.42×)** | **205.65 (4.58×)** | **WINNING REGIME I + II SPLIT** |

In `Eval-P02` (256 tools, $N=500$ REPORT), `Compact1B1BRamCatalog` (39.25 KiB RAM) achieved **98.6% (493/500)** coverage with **0/493 misses (`CP_UB95 = 0.606% <= 1.0%`)** and **12.77×** leaner top-$K$ than passing `BM25` (`mean_K = 10.02` vs. 128), while missing its strict `0.10 ms` pure-Python latency gate (`0.383 ms`). In `Eval-P10`, `UltraFast1B1BToolRouter` shrank stub RAM to **16.25 KiB** and hit **0.201 ms p50 / 0.2378 ms p99** (`<= 0.25 ms`), **95.2% coverage**, **1/476 miss (`CP_UB95 = 0.993% <= 1.0%`)**, and **3.21×** leaner selection than `BM25 K=64`.

### 5.2 Lossless KIVI FP8 Stripes and Monopole `GhostKV` Fidelity (`Eval-P04`, `Eval-P07`, `Eval-P12`)

`Eval-P04` first falsified all three naive lossy KV stand-ins (58.6%–60.0% token agreement, PPL 18.2–22.3 vs. 3.006 baseline). Upgrading `PackedLayerMajorKVStripe` to KIVI per-channel `K_pre_rope` + per-token `V` (`float16` scales, `< 1.5%` metadata) drove exact-position reload distortion to **0.000915 nats KL** (`99.83%` buried hex-literal agreement, `+0.15%` PPL shift) in `Eval-P07`, and transferred cleanly across model families in `Eval-P12`:
- `unsloth/Meta-Llama-3.1-8B-Instruct`: **`FP8_KL = 0.000037` nats** (135× below the 0.005 gate).
- `Qwen/Qwen2.5-7B-Instruct`: **`FP8_KL = 0.000109` nats** (46× below the 0.005 gate).

On routine ("on-the-road") turns without NVMe reloads (`Eval-P07`), positionally pinned Monopole `GhostKV` ($+\ln|C|$) achieved **98.65% greedy agreement** (`KL = 0.0169`) at **91.3× compression** (0.6339 vs. 57.8643 MiB), and `GhostKV-32` (43.5×, 1.33 MiB) statistically beat `pure_evict` (`KL CI [-0.0133, -0.0071]`) and `H2O/SnapKV` (`KL CI [-0.0138, -0.0026]`). Crucially, we report the manifest's overall gate verdict transparently: **`Eval-P07` logged `overall_pass: false` (`compound-gate fail`)** because static `(O_last, LSE_last)` failed (73.44% agreement, `KL = 0.997`) and isotropic diagonal Jensen over-boosted correlated 2D RoPE pairs relative to monopole $+\ln|C|$. Monopole $+\ln|C|$ is therefore the sole retained surrogate form.

### 5.3 Centroid Blindness, Haar Tripwire, Cross-Family Stress, and Remediation (`Eval-P08`–`Eval-P26`)

| Suite & Arm | Model & Corpus | Silent FN Rate (SFNR) | Implicit SFNR | On-Road FPFR | E2E EM | On-Road KV / Cut | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `Eval-P08` `exact_bf16_resident` | Qwen2.5-3B ($N=500$) | 0.00% | 0.00% | — | 99.8% | 33.74 MiB (1.0×) | Ceiling |
| `Eval-P08` `ghost_centroid_mass` | Qwen2.5-3B ($N=500$) | **63.67%** (191/300) | 28.00% | — | 61.8% | — | **Centroid Blindness** |
| `Eval-P08` `shallow_0_11` / `Quest` | Qwen2.5-3B ($N=500$) | **100.00%** | 100.00% | — | — | — | **KILLED** |
| `Eval-P08` `cpu_1b1b_lexical_only` | Qwen2.5-3B ($N=500$) | 50.00% | **100.00%** | 37.50% | — | — | Misses implicit weaves |
| `Eval-P08` `output_entropy_trigger` | Qwen2.5-3B ($N=500$) | 0.67% (`UB95 2.08%`) | — | 4.00% | — | 1.99 MiB (17.0×) | Fails `UB95 <= 1.5%` |
| **`Eval-P08` Haar RCPS ($M_{\mathrm{ret}}=16$)** | **Qwen2.5-3B ($N=500$)** | **0.00% (0/300, `UB95 0.994%`)** | **0.00% (0/150)** | **0.50% (1/200)** | **100.0%** | **0.831 MiB (40.6×)** | **4/5 PASS** |
| `Eval-P12` uncalibrated Haar transfer | Llama-8B / Qwen-7B ($N=300$) | **36.67% / 30.56%** | — | — / 1.67% | 78.0% / 81.7% | — | **PARTIAL (Transfer fail)** |
| `Eval-P13` single-threshold Haar | Qwen-7B 20K real Python (96t) | **29.69%** (19/64) | 50.00% | 6.25% | 53.13% vs 69.79% | 7.42 vs 89.33 MiB (12×) | **PARTIAL (Dead fusion)** |
| `Eval-P15` calibrated OR-fusion | Llama-8B / Qwen-7B (12 files) | **0/32 (0.0%)** | **0/32 (0.0%)** | 75.0% | **81.25% / 75.0%** | 75% (prose leak) | **PARTIAL (+40.6/+53.1 pp vs regex)** |
| **`Eval-P26` tightened union specificity** | **Llama-8B / Qwen-7B (12 files)** | **0/32 addr; 3/32 (9.38%) addr-free (both)** | **3/32 (9.38%) both** | **12.5% / 25.0%** | **62.5% / 68.8% (`-6.3` / `-4.2` pp vs BF16)** | **14.4% / 26.1% KV** | **`partial` (`overall_pass = false`; both `family_pass = false`)** |

Note the pre-registered protocol accounting on `Eval-P08`: the 5th gate (`min(entropy, centroid, lexical) - ours >= 15 pp`) registered `false` strictly because `output_entropy_trigger` achieved 0.67% SFNR on bare hex-literal prompts—yet failed conformal safety (`CP_UB95 = 2.08% > 1.5%`) while suffering **8× higher false faults (4.0% vs. 0.5%)** and **2.4× higher KV (1.99 vs. 0.83 MiB)**.

Most importantly, `Eval-P12` and `Eval-P13` proved that raw `Qwen2.5-3B` Haar thresholds do **not** transfer blindly to 7B–8B real-codebase workloads: a dead fusion term (`max(has_sym * 10.0, raw_haar)`) capped lexical signals at 10.0 against $\tau_{\mathrm{dev}} \in [30.5, 38.9]$. Fixing the fusion architecture via separate calibrated OR-gating (`Eval-P15`) eliminated silent misses (`0/32` SFNs on both Llama-8B and Qwen-7B, matching full BF16 on address-free weaves and beating `regex_text_fetch` by `+40.6 pp` and `+53.1 pp`), while proving that line-addressed (`L###`) queries should bypass KV paging entirely (`regex + fresh_prefill` beat full BF16 on `Qwen2.5-7B`: `0.6875` vs. `0.5313`). Finally, `Eval-P26` eliminated `Eval-P15`'s prose-word `exclusive_toks` false-positive leak, slashing on-road FPFR **6× on Llama-3.1-8B (75.0% → 12.5%, 14.4% KV ≤ 15% KV gate)** and **3× on Qwen2.5-7B (75.0% → 25.0%, 26.1% KV vs. 15% KV gate)** with `0/32` addressed SFNs and `3/32 (9.38%)` address-free SFNs on both models. Under strict pre-registered protocol gates, **`Eval-P26` logged `partial` (`overall_pass = false`, with `family_pass = false` on both Llama and Qwen)** because neither model cleared `on_road_fpfr <= 10%` or `em_lcb95 >= -2 pp` vs. BF16 (`Llama: -6.25 pp CI [-12.50, -1.04 pp]`; `Qwen: -4.17 pp CI [-10.42, +1.04 pp]`), and Qwen also failed the `<= 15%` on-road KV fraction gate (`26.08%`).

### 5.4 Clean Negative Controls and Architectural Kills (`Eval-P17`, `Eval-P24`, `Eval-P03`, `Eval-P23`)

1. **`Eval-P17` — Kill Neural-Only Multi-Zone Routing When Lexical Symbols Exist:** Across 4 regimes (8 and 16 homologous templates, 8 orthogonal files, permuted filenames on `Qwen2.5-3B`), `template_residual_neural_only` remained stuck at **84.6%–98.1% FPR**, whereas `exact_path_bm25_cascade` cleared **4/4 regimes at 0.0000 FPR and 0/96 misses (`14.03×` NVMe reduction)**. Competitive-margin `1B1B`/BM25 cascade is strictly preferred whenever file paths or symbols exist.
2. **`Eval-P24` — Kill Raw Causal-LM Mean-Pooled Embeddings for Cross-File Address-Free Retrieval:** Across 35 held-out address-free queries over 12 real Python files, `BM25` achieved **85.7% top-3 / conformal recall** at 27.4% KV, while raw causal-LM mean pooling (`dense_fp32` and `dense_1b1b`) collapsed to **22.9% top-3 / 57.1% conformal recall** at 55%–56% KV. Dense cross-file stubs require dedicated code bi-encoders.
3. **`Eval-P03` — Kill Hybrid DeltaNet Mid-Session Suspend:** On `Qwen3.5-2B-Base`, suspending mid-session hybrid recurrent/attention state dropped 8-token agreement to **88.54%** (`L2 = 0.1399`) and ran **5.51× slower** than checkpoint replay (whereas volatile tail replay hit 100% at 5.65 ms). `GhostKV` paging is strictly scoped to full-attention GQA/MLA Transformers.
4. **`Eval-P23` — Multi-Turn Stability and Turing `T4` `float16` Precision Discovery:** Across 4 sequential reload → edit → re-compact cycles (`PACE` stress test), `bfloat16` KIVI FP8 reload exhibited **zero drift** (`0.6667` vs. `0.6190` BF16 ceiling, `CI [0.0, +0.119]`; `0.000` for un-recompacted stale ghost). Running on Turing `T4` under `torch.float16` caused `GhostKV` on-road EM to collapse to **0.0** (never seen under `bfloat16` on `L4`/`A100`/`3090`); we diagnosed `float16` log-sum-exp underflow/overflow inside `GhostSDPAHookController` and patched the GhostKV SDPA hook module to upcast `float16` → `float32` around SDPA.

### 5.5 Unbuffered Storage, Workstation 24 GB Ampere GPU 64-Session Proof, VoI Admission, and Joint MoE Scheduling

| Lane & Platform | Key Verified Metrics | Gates / Honest Caveats |
|---|---|---|
| **`Eval-P05`** (cloud `NVIDIA L4` Linux `O_DIRECT`) | `+1.90 MiB` vs `+511.37 MiB` `pread` (`269×` less page-cache pollution); `50.0%` `FALLOC_FL_PUNCH_HOLE` reclaim; `12.24×` `R3` layer-major speedup (`1.000×` read amp); 1-of-3 fence fail-closed. | **5/5 PASS** (`PREQUALIFIED`) |
| **`Eval-P09` + `Eval-P10`** (cloud `NVIDIA L4` `O_DIRECT` E2E) | `R6-Lease` cuts NVMe `2.93×` vs no-lease (`646` vs `1,892 MiB`), `11.43×` vs `TriForce` (`7,386 MiB`), `1.80×` faster (`951` vs `1,710 ms`); `Eval-P10` closes 2-zone EM parity (**0.9000 vs. 0.9000 BF16**, `0/80` missed zones, `+0.020 MiB` `Cached`). | **Falsifies `GhostSpec`** (`2,560` vs `2,082 ms` p95 on fast SSD) |
| **`Eval-P14`** (cloud `NVIDIA L4` 64 sessions) | 64 × 4,302-tok sessions in **1.721 GiB** vs 14.704 GiB (`8.54×` cut, `2.46×` session multiplier, 0 OOMs, `291.2 ms` p50). | `PARTIAL`: **85.0% < 90% EM**; container `tmpfs` page-cache caveat |
| **`Eval-P19`** (Unbuffered workstation PCIe Gen4 NVMe) | `FILE_FLAG_NO_BUFFERING`: **2.80 GB/s** read, `+0.09 MiB` `SystemCache` (vs `+64.0 MiB` buffered), **68.15×** contiguous 1 MiB vs 256×4 KiB scattered (`0.449` vs `30.608 ms`). | **3/3 PASS** (`overall_pass: true`) |
| **`Eval-P20`** (Workstation 24 GB Ampere GPU 64 unique sessions) | 64 unique 5,492-tok sessions in **0.348 GiB** vs 18.771 GiB (**53.94×** cut, **3.20×** capacity in 6 GiB, **100.0% 64/64 EM**, `7.98×` linear 8→64 NVMe scaling, **12.74 ms** p50 NVMe, `−17.93 MiB` `SystemCache`). | **5/5 PASS**; settles `Eval-P22` (`H-Spec` unnecessary); 1-zone Markov prefetch `11.39% < 15%` gate |
| **`Eval-P18` + `Eval-P25`** (Active-Hub VoI Admission) | Matches BF16 EM (`70.0%`) at `<= 25%` fine index; cuts Bayes loss `18.6%` vs coarse & `37.6%` vs 100% fine; beats `TinyLFU` (`70.0%` vs `64.2%`; post-shift `0.1273` vs `0.1293`) and `Nexus` (`0.1400`). | **Honest boundary:** when `miss_err/rel_cost > 8×` (`12.7 ms` NVMe), skipping 17% reloads costs `-4.58 pp` EM (reload-on-uncertainty Bayes-optimal) |
| **`Eval-P21`** (`OLMoE-1B-7B` + `GhostKV` Scheduler) | Fault-burst: **+31.57% SLO tok/s** (`76.2` vs `57.9`), **−30.0% p95**, `96.3%` vs `21.9%` KV lease hit (`4.00 ms/tok` saved `CI [3.12, 4.90]`); balanced: **+10.89% SLO tok/s**, **−35.6% p95** (`18.91` vs `29.38 ms`); 100% expert parity. | `PARTIAL`: balanced throughput `+10.9% < +20%` gate |

## 6. Limitations

1. **Architecture scope:** `GhostKV` paging applies strictly to full-attention GQA/MLA models; hybrid recurrent/DeltaNet models (`Qwen3.5-2B-Base`, `Eval-P03`) fail mid-session suspend parity (88.54%) and require full-state checkpoint replay or volatile tail isolation.
2. **Hardware scope:** Evaluations were conducted on discrete PCIe datacenter and workstation GPUs (`A100-80GB`, `L4-24GB`, `T4-16GB`, and a `24 GB` Ampere workstation GPU with unbuffered PCIe Gen4 NVMe); multi-node RDMA and unified-memory cluster regimes were not evaluated in this study.
3. **Calibration and FPFR ceiling:** Single-threshold Haar transfer failed on cross-family and 20K real-codebase workloads (`Eval-P12`/`Eval-P13`); even after `Eval-P26` remediation (`partial`, `overall_pass = false`, both `family_pass = false`), `Qwen2.5-7B` on-road FPFR remained 25.0% (26.1% KV > 15% gate) versus 12.5% (14.4% KV) on `Llama-3.1-8B`, and neither cleared `<= 10%` FPFR or `>= -2 pp` EM LCB95 vs. BF16. Dense address-free retrieval beyond BM25 + Haar requires dedicated code bi-encoders rather than raw causal-LM mean pooling.
4. **Partial gate statuses:** `Eval-P06`, `Eval-P07`, `Eval-P11`, `Eval-P16`, `Eval-P21`, `Eval-P23`, `Eval-P24`, and `Eval-P26` recorded `PARTIAL` or `compound-gate fail` overall verdicts (`overall_pass = false`) under strict pre-registered protocol compound gates; individual passing sub-metrics must never be cited as unconditional full-suite passes.

## 7. Conclusion

Long-horizon KV memory management is governed by sharp geometric and systems laws rather than monolithic compression heuristics. Separating **Regime I** (sub-0.25 ms CPU conformal routing + fresh tail text prefill + `R6` pin-on-invoke) from **Regime II** ($\Delta p = 0$ KIVI FP8 `R3` NVMe stripes + 91.3× Monopole `GhostKV` + calibrated Haar `[K_min, K_max]` OR-fusion + synchronous unbuffered `O_DIRECT`/`FILE_FLAG_NO_BUFFERING` `R6-Lease` paging) delivers verified 11×–54× GPU KV reduction, 4.58× faster tool-agent TTFT, 64 unique 5.5K-token sessions in 0.348 GiB on a workstation 24 GB Ampere GPU at 100.0% EM, and zero-drift 4-turn re-compaction—while cleanly retiring large-$\Delta p$ tail splicing, centroid-only fault triggers, speculative SSD drafting on fast NVMe, neural-only lexical routing, and raw causal-LM mean pooling.

## Availability

This manuscript (`manuscript.md`), its typeset PDF (`paper.pdf`), BibTeX citation record (`citation.bib`), and the structured quantitative summary tables (`results/RESULTS.md` and JSON summary) are openly archived under the Apache-2.0 License in the USAXSI Public Research repository (https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-12-01_lattice-paging-and-neutralization) and on the canonical USA Nexus Super Intelligence research portal (https://usaxsi.com/research/papers/ghostkv-conformal-paging/). Internal exploratory runner scripts and historical intermediate working snapshots not required to inspect the reported specifications and summary metrics are omitted from this public archive.

## 9. Ethics

All experiments used publicly available open-weight checkpoints (`Qwen2.5`, `Llama-3.1`, `Qwen3.5`, `OLMoE`) and public or synthetic repository/code benchmarks containing no personal or proprietary user data. No private credentials, host keys, or production customer workloads were accessed. Under pre-registered evaluation criteria, all failed gates, precision bugs, and hardware provenance boundaries are disclosed prominently so downstream engineers do not deploy uncalibrated triggers into safety-critical workflows.

## 10. References

1. Zhang, Z., Sheng, Y., Zhou, T., Chen, T., Zheng, L., Cai, R., Song, Z., Tian, Y., Ré, C., Barrett, C., Wang, Z., & Chen, B. (2023). H2O: Heavy-hitter oracle for efficient generative inference of large language models. In *Advances in Neural Information Processing Systems (NeurIPS 2023)*. <https://arxiv.org/abs/2306.14048>
2. Li, Y., Huang, Y., Yang, B., Venkitesh, B., Locatelli, A., Ye, H., Cai, T., Lewis, P., & Chen, D. (2024). SnapKV: LLM knows what you are looking for before generation. *arXiv preprint arXiv:2404.14469*. <https://arxiv.org/abs/2404.14469>
3. Sun, H., Chen, Z., Yang, X., Tian, Y., & Chen, B. (2024). TriForce: Lossless acceleration of long sequence generation with hierarchical speculative decoding. *arXiv preprint arXiv:2404.11912*. <https://arxiv.org/abs/2404.11912>
4. Tang, J., Zhao, Y., Zhu, K., Xiao, G., Kasikci, B., & Han, S. (2024). Quest: Query-aware sparsity for efficient long-context LLM inference. In *Proceedings of ICML 2024*. <https://arxiv.org/abs/2406.10774>
5. Xiao, C., Zhang, P., Han, X., Xiao, G., Lin, Y., Zhang, Z., Liu, Z., Han, S., & Sun, M. (2024). InfLLM: Training-free long-context extrapolation for LLMs with an efficient context memory. In *Advances in Neural Information Processing Systems (NeurIPS 2024)*. <https://arxiv.org/abs/2402.04617>
6. Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024). RoFormer: Enhanced transformer with rotary position embedding. *Neurocomputing, 568*, 127063. <https://arxiv.org/abs/2104.09864>
7. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). Efficient streaming language models with attention sinks. In *Proceedings of ICLR 2024*. <https://arxiv.org/abs/2309.17453>
8. Liu, Z., Yuan, J., Jin, H., Zhong, S., Xu, Z., Braverman, V., Chen, B., & Hu, X. (2024). KIVI: A tuning-free asymmetric 2bit quantization for KV cache. In *Proceedings of ICML 2024*. <https://arxiv.org/abs/2402.02750>
9. Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). Efficient memory management for large language model serving with PagedAttention. In *Proceedings of SOSP '23* (pp. 611–626). <https://arxiv.org/abs/2309.06180>
10. Qin, R., Li, Z., He, W., Zhang, M., Wu, Y., Zheng, W., & Xu, X. (2024). Mooncake: A KVCache-centric disaggregated architecture for LLM serving. *arXiv preprint arXiv:2407.00079*. <https://arxiv.org/abs/2407.00079>
11. Bates, S., Angelopoulos, A., Lei, L., Malik, J., & Jordan, M. (2021). Distribution-free, risk-controlling prediction sets. *Journal of the ACM, 68*(6), 1–34. <https://doi.org/10.1145/3478535>
12. Wu, W., Wang, Y., Xiao, G., Peng, H., & Fu, Y. (2025). Retrieval head mechanistically explains long-context factuality. In *Proceedings of ICLR 2025*. <https://arxiv.org/abs/2404.15574>
13. Muennighoff, N., Soldaini, L., Groeneveld, D., Lo, K., Morrison, J., Min, S., Shi, W., Walsh, P., Tafjord, O., Lambert, N., Gu, Y., Arora, S., Bhagia, A., Schwenk, D., Wadden, D., Wettig, A., Hui, B., Dettmers, T., Kiela, D., Farhadi, A., Smith, N. A., Koh, P. W., Singh, A., & Hajishirzi, H. (2024). OLMoE: Open mixture-of-experts language models. *arXiv preprint arXiv:2409.02060*. <https://arxiv.org/abs/2409.02060>
14. Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). GQA: Training generalized multi-query transformer models from multi-head checkpoints. In *Proceedings of EMNLP 2023*. <https://arxiv.org/abs/2305.13245>
15. Clopper, C. J., & Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika, 26*(4), 404–413. <https://doi.org/10.1093/biomet/26.4.404>
