# One-Million-Token Exact-BF16 Context on a Single 24 GB GPU: Lossless Scale Expansion, Piecewise Sliding-Window Capture, and Three-Tier Sparse Paging for Inkling-2-Mini

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Completed & Published:** 2026-12-09  
**Release Cohort:** `2026-12-09_small-gpu-1m-exact-bf16`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/inkling-1m-exact-bf16-rtx3090/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research · https://github.com/mattmre/inkling-1m-exact-bf16

---

## Abstract

Consumer and single-workstation `24 GB` GPUs reach a hard physical capacity ceiling between `64K` and `128K` tokens when model weights, intermediate activations, and a dense `bfloat16` key-value (KV) cache must co-reside in device memory. Standard workarounds either requantize model weights (`Q4_K_M` / `AWQ`), quantize the KV cache (`FP8` / `INT8` / `INT4`), or offload dense KV prefixes across PCIe at sub-token-per-second decode rates. In this applied systems study on a single `NVIDIA GeForce RTX 3090` (`24,576 MiB` GDDR6X, `SM_86`, `PCIe 4.0 x16`, `63.9 GiB` host RAM under a `31.0 GiB` WSL2 process ceiling), we evaluate how far `Inkling-2-Mini-Derisked` (`max_position_embeddings = 1,048,576`) can be pushed in `vLLM 0.35.0` under a strict zero-loss constraint: **unmodified native checkpoint weights (`0%` weight requantization) and `100%` exact `bfloat16` KV representation across every memory tier**.

Exploiting `Inkling-2-Mini`'s looped hybrid schedule—`24` physical layers with a three-pass recurrence over layers `[6, 18)`, yielding `40` local `1,024`-token sliding-window visits and only `8` full-context global visits (`32,768 B/tok` global BF16 KV, or `32.0 GiB` at `1M` tokens and `64.0 GiB` at `2M` tokens)—we combine five systems techniques: (1) fixed-width `6-bit`/`4-bit` in-register expert-scale expansion (`364.5 MiB` saved, bit-identical BF16 GEMMs) plus host-pinned `(201024, 2304)` token embeddings (`1,339.7 MiB` device memory released); (2) `8`-break `PIECEWISE` CUDA graph capture keeping all `40` local visits inside device graphs paired with `FULL_DECODE_ONLY` Sliding DSpark speculative verification (`8,192`-token window, `256-byte` FP32 on-the-fly RoPE matching stock tables with `0.0` BF16 difference across `0..2,097,151`); (3) unbalanced farthest-point L2 (`FPS-L2`) GPU page indexing (`64` tokens / `256 KiB` per page) with seeded orthogonal Haar outward-rounded FP16 bounding boxes ($K_{\min} \le K_{\text{exact}} \le K_{\max}$, `0` upper-bound violations) for risk-controlled page escalation; (4) a three-tier exact-BF16 pager spanning a `2.0 GiB` (`8,192`-page) Tier-0 VRAM slab, inclusive Tier-1 pinned host RAM (`0.87 ms` single-sync `32`-page `8 MiB` DMA fault), and write-once `2 MiB` `O_DIRECT` Tier-2 NVMe superpages; and (5) an `SM_86` split-K Triton paged-attention kernel (`0.188 ms` `T = 8` verify, `<= 0.00098` BF16 parity) with single-specialization `O(n_{\text{cand}})` speculative page-union deduplication (`0.105 ms` at `2M`).

On the identical `24 GB` `RTX 3090` where stock `vLLM 0.35.0` runs out of memory from `128K` through `2M`, an auto-gear launcher (`AUTO_GEAR=1`) serves dense in-VRAM `128K` (`127,479` tokens) at **`197.55 tok/s` (`6/6` exact keys, `0 B` NVMe)**, `256K` (`257,850` tokens) at **`51.42 tok/s` average / `63.4 tok/s` peak (`6/6`, `0 B` NVMe, `3.03×` initial paged decode)**, `512K` (`523,118` tokens) at **`30.86 / 39.8 tok/s` (`6/6`, `4.41×` NVMe read reduction via all-8-head `R = 2` indexing)**, and locks **`1M` (`1,035,134` tokens, `32.0 GiB` exact BF16 KV) at `6/6` exact recall (`14.67 / 23.6 tok/s`, `5.49` accepted tokens/step, `0` OOMs)**, while executing a **`2M` (`2,092,163`-token, `64.0 GiB` KV) operational stretch at `5/6` exact recall (`8.32 / 13.3 tok/s`)** up to `1.92M` tokens of lookback. On hidden real-workload graders (`0.0 MiB` NVMe, `temperature = 0.0`), exact BF16 passes **`38/38` `unittest` assertions on `64K` multi-file Python bug repair (`92.46 tok/s`)** and **`5/5` fields on four-hop architecture-decision reconciliation at both `64K` (`73.61 tok/s`) and `256K` (`37.56 tok/s`)**, while `2×32K` shared-pool concurrency achieves `24/24` exact recall (`80.7 tok/s` peak). We also report negative results candidly: `256K` greedy multi-file coding enters a chain-of-thought repetition loop (`finish_reason = length`, counted as not passed), and an opt-in `int8_g32` page codec (`1.882×` smaller, `0.0 MiB` NVMe at `512K` `6/6`) triggers occasional chain-of-thought self-doubt loops on `256K` needles due to `< 0.004` logit perturbations on `NVFP4`-expert NoPE layers, motivating why exact `bfloat16` remains the default.

---

## 1. Introduction

Single-GPU workstations equipped with `24 GB` consumer or prosumer cards (such as the `NVIDIA GeForce RTX 3090`, `RTX 4090`, or `L4`) remain the primary local development and air-gapped deployment target for many engineering, forensic, and scientific teams. On these devices, long-context serving collides with an arithmetic wall long before reaching a model's trained context horizon. When native model weights consume `17.6–18.4 GiB` of the `24,576 MiB` physical frame buffer, fewer than `6 GiB` remain for CUDA allocator state, activation scratchpads, speculative drafting buffers, and the KV cache.

For `Inkling-2-Mini-Derisked` [1], trained with `max_position_embeddings = 1,048,576`, the text tower is not a uniform transformer stack. Its `24` physical layers execute a three-iteration loop across layers `[6, 18)`, producing **`48` effective layer visits per token**: `40` local sliding-window visits (`W = 1,024` tokens) and **`8` full-context global attention visits**. While the `40` local visits require a bounded fixed-size ring buffer, the `8` global visits (`H_{kv} = 8` KV heads, head dimension $D = 128$, `2` bytes per `bfloat16` element for both $K$ and $V$) grow linearly at:

$$\text{Bytes}_{\text{global KV}}(L) = 8 \times 2 \times 8 \times 128 \times 2 \cdot L = 32{,}768 \, L \text{ bytes}$$

Consequently, an exact `bfloat16` global KV cache occupies `2.0 GiB` at `65,536` (`64K`) tokens, `4.0 GiB` at `131,072` (`128K`) tokens, `8.0 GiB` at `262,144` (`256K`) tokens, **`32.0 GiB` at `1,048,576` (`1M`) tokens**—exceeding the entire `24 GB` GPU—and **`64.0 GiB` at `2,097,152` (`2M`) tokens**. Under stock `vLLM 0.35.0` [2], dense device allocation serves `64K` (`98.02 tok/s` median short `T3` inside a `65,536` window), reaches its ceiling near `~69K`, and terminates with out-of-memory (`OOM`) crashes across `128K`, `256K`, `512K`, `1M`, and `2M`.

### 1.1 Scope: Applied Systems Execution vs. Algorithmic Novelty

It is important to state clearly what this work is and what it is not. Moving KV blocks across GPU HBM, host DRAM, and NVMe storage (`LMCache` [12]) and selecting query-relevant KV pages via per-page bounding summaries (`Quest` [9], `InfLLM` [10], `ShadowKV` [11]) are established systems ingredients. However, distributed prefix-cache engines are primarily designed to stash prefill tensors across multi-GPU clusters and reload the full dense cache onto large-HBM accelerators prior to decoding; streaming all `32.0 GiB` of a `1M`-token cache across a `PCIe 4.0 x16` link on every generated token would cap a single `24 GB` card below `1 tok/s`.

Rather than proposing a new attention paradigm or altering model weights, this study investigates an applied engineering question: *can a single `24 GB` `SM_86` GPU serve unmodified checkpoint weights and `100%` exact `bfloat16` KV pages across `128K` to `1M+` context inside production `vLLM 0.35.0` at interactive multi-ten-token-per-second rates up to `512K` and `15–24 tok/s` at `1M`, with zero OOMs and full disclosure of every regime where throughput or greedy reasoning degrades?*

Our released `Apache-2.0` package (`inkling-1m-exact-bf16` [14], `191` unit tests) documents five concrete systems findings:

1. **Lossless Weight-Side Memory Reclaim Enables In-Graph Dense `128K` at `197.55 tok/s` (§3.1, §4.1).** Packing `40` `NVFP4` and `8` `MXFP8` expert scale tensors into fixed-width `6-bit` and `4-bit` records expanded in registers (`364.5 MiB` saved, bit-identical BF16 GEMM outputs, `+0.46%` short-decode parity) and pinning the `(201024, 2304)` token embedding on host RAM (`1,339.7 MiB` device memory freed) unlocks a `FULL_DECODE_ONLY` dense `128K` gear (`Phase1LosslessWorker`) running at `197.55 tok/s` (`6/6` exact keys) where stock `vLLM 0.35.0` OOMs.
2. **Schedule-Aware `8`-Break Piecewise Graphs and `256-Byte` RoPE DSpark (§3.2).** Splitting `Inkling2Attention` so `40` local visits stay captured inside `PIECEWISE` CUDA graphs while only `8` global visits break to the sparse pager—and replacing a multi-million-position `cos/sin` allocation in Sliding DSpark with a `256-byte` FP32 on-the-fly RoPE kernel (`0.0` BF16 parity error up to `2M`)—cuts `64K` prefill TTFT `4.1×` (`148.3 s -> 36.3 s`) and sustains `5.49` accepted tokens per step at `1M` (`5.14` at `2M`).
3. **Outward-Rounded FP16 Haar Certificates Over Uncompressed `BF16` Pages (§3.3).** Indexing `64`-token (`256 KiB`) pages via unbalanced `FPS-L2` centroids and outward-rounded Haar bounding boxes ($K_{\min} \le K_{\text{exact}} \le K_{\max}$) keeps the `1M` 8-head `R = 4` GPU index within `0.791 GiB` (`1.13 ms` median search) and exposes a four-head coverage defect (`KEY_5` missed at depth `0.88` when heads `4..7` are unindexed, resolved to `6/6` with `4.41×` lower NVMe reads under all-8-head `R = 2`).
4. **Inclusive Tier-1 RAM and Write-Once `O_DIRECT` NVMe Superpages (§3.4, §4.2).** Making pinned host RAM inclusive (`0.87 ms` single-DMA `32`-page `8 MiB` fault) triples `256K` decode speed (`16.95 -> 51.42 tok/s` avg, `63.4 tok/s` peak, `0 B` NVMe), while dropping clean Tier-2 pages from eviction spills reduces `2M` NVMe writes to `0.99×` KV size (`63.09 GiB` written on `64.0 GiB` KV).
5. **Real-Workload Verification and Precision Sensitivity Boundaries (§4.3, §5).** Exact `bfloat16` passes `38/38` hidden `unittest` assertions on `64K` multi-file Python bug repair (`92.46 tok/s`) and `5/5` fields on `64K` and `256K` four-hop specification synthesis (`73.61` and `37.56 tok/s`, `0.0 MiB` NVMe), while exposing why `256K` greedy chain-of-thought coding loops and why `< 0.004` perturbations under an opt-in `int8_g32` KV codec induce self-doubt loops on `NVFP4` NoPE layers.

---

## 2. Related Work and Upstream Attribution

This system operates as a reversible local patch and worker extension atop open-source models and inference engines:

- **Looped Hybrid Architecture and Native Speculation.** Thinking Machines Lab designed `Inkling-2-Mini` [1], including its looped `[6, 18)` recurrent schedule, native `NVFP4`/`MXFP8` Mixture-of-Experts weights, Multi-Token Prediction (`MTP`), and probabilistic `DSpark` drafter (exercised here on the `Inkling-2-Mini-Derisked` checkpoint, revision `c352150a`).
- **Serving Runtime and Expert Kernels.** `vLLM 0.35.0` [2] (`vllm-project/vllm`, recipe baseline `130bbe3e`) provides the `V1` engine, `PIECEWISE` CUDA graph runner, and `Inkling` attention prologue/relative-attention/gate-sink reference targets. Expert GEMMs on `SM_86` execute via `humming-kernels 0.1.20` [3], compiled alongside custom kernels in `Triton 3.8.0` [4] on `PyTorch 2.14.0+cu130` [5], drawing on fused split-K and paged attention principles from `FlashAttention` [6] and `FlashInfer` [7].
- **Consumer-GPU Quantized and Blackwell Baselines.** On `RTX 3090`, `llama.cpp` (`b13077`) [8] running `Q4_K_M` requantized weights (`freakyskittle` GGUF + `DFlash2` draft) provides a weight-quantized speed reference (`76.13 tok/s` alone, `92.72 tok/s` with `DFlash2`). On `RTX 5090` (`SM_120`), Lotar and MiaAI-Lab (`lotar/inkling-2-mini-rtx`, `v6h` `d1f21853`) [13] established high-throughput Blackwell recipes (`230.9 tok/s` short `T3`, `341` engine `tok/s` at `64K` inside a `256K` configured window). Independent consumer-GPU projects such as Tarun Tomar's eager self-speculation demo and Sfumato AI's `seppia` (`BUSL-1.1`, zero shared code) explore orthogonal design points.
- **Query-Aware Sparse Attention and Tiered KV Storage.** `Quest` [9] introduced query-aware page-level min/max bounding boxes for skipping cold KV blocks; `InfLLM` [10] separated initial sinks, local windows, and retrieved context blocks; `ShadowKV` [11] combined low-rank/compressed certificates with offloaded token retrieval; and `LMCache` [12] formalized multi-tier GPU/CPU/disk KV movement. Unlike lossy KV substitutes, our index stores outward-rounded FP16 Haar certificates strictly for admission/escalation while preserving bit-exact `bfloat16` pages across all three storage tiers.

---

## 3. Five-Pillar Exact-BF16 Serving Architecture

### 3.1 Lossless Expert-Scale Packing and Host-Pinned Embedding Reclaim

Fitting a `2.0 GiB` hot KV slab alongside `~18 GiB` of native weights on a `24.0 GiB` (`24,576 MiB`) GPU without altering a single weight or scale value requires reclaiming static memory fragmentation. An initial base-plus-bitplane scale directory reduced sampled `64K` serving peak memory by `427 MiB` (`23,584 -> 23,157 MiB`) with identical `12`-item `T7` grading, but incurred a `-16.3%` short-decode penalty (`98.02 -> 82.00 tok/s`) from pre-GEMM expansion staging.

To eliminate staging overhead, `inkling_fixed_scale_loader.cuh` and `inkling_humming_fused_worker.py` pack `40` `NVFP4` expert scale tensors to `6 bits/scale` and `8` `MXFP8` scale tensors to `4 bits/scale`, expanding records asynchronously in registers inside the `SM_86` Humming loader:

$$1{,}401{,}421{,}824 \text{ B} \longrightarrow 1{,}019{,}215{,}872 \text{ B} \quad (\Delta = -364.5 \text{ MiB}, \;\; 0 \text{ staging bytes})$$

Across all `48` projections, GEMM outputs are bit-identical in `bfloat16` to unmodified weights, and four-launch matched `256`-token `T3` throughput is statistically indistinguishable from stock (`102.18` vs. `101.72 tok/s`, `+0.46%`; `19/24` `T7` attempts on both arms). Next, `Phase1LosslessWorker` pins the `(201024, 2304)` token embedding table (`883.4 MiB` raw tensor plus device staging duplicate) in host RAM (`uva_graph_safe = true`), releasing **`1,339.7 MiB`** of device VRAM. Under `AUTO_GEAR=1`, contexts $\le 131{,}072$ tokens route directly to `Phase1LosslessWorker` with `FULL_DECODE_ONLY` CUDA graphs, admitting full dense `128K` BF16 KV in VRAM at `197.55 tok/s`.

### 3.2 Schedule-Aware `8`-Break Piecewise Graphs and `256-Byte` RoPE Sliding DSpark

Above `128K` tokens, global KV pages must fault across PCIe, which is incompatible with monolithic full-model CUDA graph capture. Conversely, running all `48` visits eagerly forfeits the `100+ tok/s` in-VRAM regime. Our reversible `apply_vllm035_inkling_patches.py` patch partitions `Inkling2Attention` by visit kind:

- **`40` Local Visits (`W = 1,024`):** Captured inside `PIECEWISE` CUDA graphs using device-resident sliding-window buffers.
- **`8` Global Visits:** Annotated with `@eager_break_during_capture` to invoke the three-tier sparse global bridge (`Phase3SparsePagedWorker`).

Speculative decoding uses `Inkling`'s native Sliding `DSpark` drafter with its global attention window capped at `8,192` tokens (`8,200` with verify slack) so the drafter itself remains eligible for `FULL_DECODE_ONLY` capture under `PIECEWISE` target execution (`7` draft tokens verified simultaneously across each `8`-break target step). Rather than preallocating a `2M`-position rotary `cos/sin` lookup table in VRAM, the drafter computes rotary phases on the fly in FP32 from a **`256-byte` `inv_freq` vector**, achieving `0.0` `bfloat16` deviation against stock tables across positions `0 .. 2,097,151`.

### 3.3 FPS-L2 GPU Page Indexing, Outward FP16 Haar Bounds, and RCPS

Each global KV page holds $B = 64$ tokens (`256 KiB` of exact `bfloat16` $K$ and $V$ across `8` heads). When a page seals during prefill, `inkling_page_index.py` builds a compact GPU routing summary without compressing or discarding the underlying `BF16` tensor:

1. **Unbalanced Farthest-Point L2 (`FPS-L2`):** Selects $R$ centroids per page ($R = 4$ on `4` or `8` heads, or $R = 2$ across all `8` KV heads, keeping equal `16`-centroid page storage) via a single Voronoi assignment without iterative Lloyd passes. Top-$K$ candidate pages ($K_{\text{top}} = 64$ pages $= 4{,}096$ global tokens plus sink/recent protection) are ranked solely by raw `FPS-L2` score.
2. **Outward-Rounded Orthogonal Haar Certificate:** Rotating keys by a seeded orthogonal Haar transform $Q \in O(D)$ ($Q Q^\top = I$), each page stores an outward-rounded FP16 hyper-rectangle $[K_{\min}, K_{\max}]$ and value radius $V_{\text{rad}}$ guaranteeing:

$$\forall d \in \{1,\dots,D\}, \quad K_{\min,d} \le (Q k_t)_d \le K_{\max,d} \implies \langle Q q_s, Q k_t \rangle \le \sum_{d=1}^{D} \max\!\big((Q q_s)_d K_{\min,d},\; (Q q_s)_d K_{\max,d}\big)$$

Outward FP16 rounding ensures zero upper-bound violations (`0` violations on soundness fixtures; `0.20 ms` scan at `32K`; `1.13 ms` median search across `1M` tokens in a `0.791 GiB` 8-head `R = 4` index, well inside a `1.20 GiB` hard cap up to `2M`). The Haar bound and Risk-Controlled Page Selection (`RCPS`) threshold govern *whether to escalate* and fetch additional pages, never reordering raw `FPS-L2` ranks. Seven exploratory approximations (`hq_a6`, `hexasphere_pca8`, `kivi_2bit`, `avgpool_rank`, `centroid_mass_trigger`, `max_max`, `cs_ub_topk`) were retired after controlled ablations and are verified at `0` runtime invocations by `inkling_phase4_benchmark.py`.

### 3.4 Three-Tier Exact-BF16 Pager and `SM_86` Split-K Triton Paged Attention

`inkling_exact_bf16_pager.py` manages `256 KiB` exact-BF16 pages across three storage tiers:

- **Tier 0 (VRAM Slab, Default `8,192` Pages = `2.0 GiB`):** Device-contiguous arena indexed directly by page ID inside `inkling_triton_paged_attn.py` (an `SM_86` split-K Triton kernel applying unsheared relative-position logits and gate-sink scaling in place; `0.188 ms` at `T = 8` verify, `<= 0.00098` BF16 parity against stock `vLLM`). Because `8` speculative verify tokens request overlapping `64`-page sets, a single-specialization `O(n_{\text{cand}})` Triton deduplication kernel (`0.105 ms` at `2M`, zero per-length recompilation) coalesces page demands before fault resolution.
- **Tier 1 (Inclusive Pinned Host RAM, Up to Process Cap):** Keeping Tier 1 *inclusive* avoids device-to-host (`D2H`) writebacks when evicting clean Tier-0 pages and coalesces a `32`-page (`8 MiB`) miss into a single asynchronous DMA transfer and stream synchronization (**`0.87 ms`**).
- **Tier 2 (Write-Once `2 MiB` `O_DIRECT` NVMe Superpages):** Cold pages spill once in `2 MiB` aligned superpages; clean pages already backed on Tier 2 are dropped without re-spilling. Prior to write-once tracking, a `1M` (`32.0 GiB` KV) run wrote `35.55 GiB`; with write-once spills enabled, the `2M` (`64.0 GiB` KV) run wrote `63.09 GiB` (`0.99×` KV size, reading `90.39 GiB`), keeping the entire overnight multi-length sweep within `104.74 GiB` of writes (`69.8%` of the `150.0 GiB` wear budget).

---

## 4. Empirical Evaluation on `1× NVIDIA GeForce RTX 3090` (`24 GB`)

All primary experiments ran on a single `NVIDIA GeForce RTX 3090` (`24,576 MiB`, `SM_86`, `PCIe 4.0 x16`, `63.9 GiB` host DRAM with a `31.0 GiB` WSL2 process cap) using unmodified `Inkling-2-Mini-Derisked` weights in `vLLM 0.35.0` (`torch 2.14.0+cu130`, `humming-kernels 0.1.20`, `Triton 3.8.0`). Six-key retrieval trials plant six `12`-character cryptographic strings across uniform depth bands and require exact character match.

### 4.1 Apples-to-Apples Context Ladder vs. Stock `vLLM 0.35.0`

Table 1 compares stock `vLLM 0.35.0` against our `AUTO_GEAR=1` exact-BF16 stack (`Phase1LosslessWorker` dense `FULL_DECODE_ONLY` for $\le 128\text{K}$; three-tier sparse pager above `128K`) on the identical `RTX 3090` and checkpoint (`0` OOMs across all rows).

| Context Window | Prompt Tokens | Stock `vLLM 0.35.0` (`24 GB`) | Exact-BF16 Mode (`AUTO_GEAR=1`) | Exact Keys | Prefill (`tok/s`) | Decode Avg / Peak (`tok/s`) | VRAM Hit / NVMe Write & Read |
| :--- | ---: | :--- | :--- | :---: | ---: | ---: | :--- |
| **Short (`T3`)** | `~40` | `98.02 tok/s` (`64K` win) | `8`-break `PIECEWISE` + `DSpark` | — | `0.12 s` TTFT | `86.05` / — | `100%` / `0 B` |
| **`4K`** | `3,360` | Serves inside `64K` win | Exact global Triton slab | **`6/6`** | `2,776` | **`164.71`** / — | `100%` / `0 B` |
| **`64K`** | `64,416` | Serves (`103.74 tok/s` @ `69K` cap) | Sparse `topk=64`, Tier-0 VRAM | **`6/6`** | `1,629` | **`108.11`** / — | `100%` / `0 B` |
| **`128K`** | `127,479` | **OOM (Crash)** | **Phase 1 Dense + `FULL_DECODE_ONLY`** | **`6/6`** | `1,078` | **`197.55`** / — | `100%` / `0 B` |
| **`256K`** | `257,850` | **OOM (Crash)** | Sparse `topk=64`, Tier 0 + incl. Tier 1 | **`6/6`** | `1,537` | **`51.42` / `63.4`** | `36.2%` / `0 B` |
| **`512K`** | `523,118` | **OOM (Crash)** | Sparse `topk=64`, 8-head `R=2`, `nb=16` | **`6/6`** | `1,045–1,489` | **`30.86` / `39.8`** | `16.4%` / `1.11` W, `0.19 GiB` R |
| **`1M` (Lock)** | `1,035,134` | **OOM (Crash)** | Sparse `topk=64`, `nb=16`, Tiers 0+1+2 | **`6/6`** | `1,400` | **`14.67` / `23.6`** | `5.0%` / `35.55` W, `18.01 GiB` R |
| **`2M` (Stretch)** | `2,092,163` | **OOM (Crash)** | Sparse `topk=64`, `nb=16`, Tiers 0+1+2 | **`5/6`** (`83.3%`) | `1,111` | **`8.32` / `13.3`** | `1.3%` / `63.09` W, `90.39 GiB` R |
| **`2×32K` Pool** | `64,026 × 2` | **OOM (`1M` server)** | Shared slab/arena (`max_num_seqs=2`) | **`24/24`** | `1,073` | **`52.8` sum / `80.7` pk** | `88.6%` / `0 B` |

Note on `64K` denominators: stock `vLLM`'s `98.02 tok/s` (`65,536` window; `103.74 tok/s` median `T3` and `247.08 tok/s` `63`-token `T1` inside a `69,632` ceiling) is a short-prompt `T3` stream, whereas the sparse server's `108.11 tok/s` decodes after a full `64,416`-token prefill (`39.5 s` TTFT) with page indexing active (short `T3` inside the `1M`-configured sparse server is `86.05 tok/s`). From `128K` upward, stock `vLLM` cannot allocate the dense KV cache on `24 GB`.

### 4.2 Progressive Bottleneck Isolation Across Optimization Stages

Table 2 isolates the quantitative contribution of each systems fix across `64K`, `256K`, and `512K`.

| Engineering Stage | Bottleneck Removed | `64K` Decode (`tok/s`) | `64K` TTFT (`s`) | `256K` Decode (`tok/s`) | `512K` Decode & NVMe Read |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **PyTorch Bridge Baseline** | Host-side `repeat_interleave` & tiled gather | `9.45` (`1.0×`) | `~180.0` | OOM | OOM |
| **Stage 1: Slab + Split-K** | `2 GiB` VRAM slab, `SM_86` Triton split-K, `256 B` RoPE `DSpark` | `70.96` (`7.5×`) | `148.3` | — | — |
| **Stage 2: `8`-Break Graph** | `PIECEWISE` local capture (`40` visits) + `DSpark` decode graph | `95.78` (`10.1×`) | **`36.3` (`4.1×`)** | `16.95` (`6/6`) | `24.20 tok/s` |
| **Stage 3: Inclusive Tier 1** | Inclusive RAM, `0.87 ms` `32`-page DMA, `0.105 ms` dedup, write-once NVMe | **`108.11` (`11.4×`)** | `39.5` | **`51.42` (`3.03×`, pk `63.4`)** | `32.09–39.8 tok/s` (`836.5 MiB` R, `1K` cap) |
| **Stage 4: All-8-Head Index** | Indexing all `8` KV heads (`R=2` / `1M` `R=4` in `0.791 GiB`, `1.13 ms`) | `108.11` (`6/6`) | `39.5` | `51.42` (`6/6`, `0 B` NVMe) | **`30.86 / 39.8 tok/s` (`6/6`, `189.75 MiB` R = `4.41×` cut)** |

Replacing Python host gathers gave `7.5×` at `64K`; capturing the `40` local visits inside `PIECEWISE` graphs cut `64K` prefill `4.1×` and lifted decode to `95.78 tok/s`; eliminating redundant `D2H` evictions via inclusive Tier-1 RAM tripled `256K` throughput (`16.95 -> 51.42 tok/s`) with zero NVMe traffic; and expanding index coverage from `4` to all `8` KV heads eliminated a depth-`0.88` `KEY_5` miss at `512K` while cutting NVMe reads `4.41×` (`836.5 -> 189.75 MiB`).

### 4.3 Real-World Coding, Four-Hop Specification Synthesis, and Opt-In `int8_g32`

Because synthetic needle recall does not exercise multi-hop reasoning or long code generation, Table 3 evaluates hidden automated graders (`run_coding_long_bench.py`, `temperature = 0.0`, `0.0 MiB` NVMe) alongside an experimental `INKLING_KV_CODEC=int8_g32` codec (`139,264 B` per sealed page = `1.882×` compression, `17.00 GiB` at `1M`, `0.161 ms` Triton `T = 8` attention, `0.4035 ms` single-DMA `32`-page H2D, bit-exact BF16 sink page `0`).

| KV Precision | Prompt Length | Evaluation Workload & Verification Rule | Outcome & Score | Decode Rate (`tok/s`) | NVMe Write |
| :--- | ---: | :--- | :--- | ---: | ---: |
| **Exact `BF16` (Default)** | `64,325` (`64K`) | `coding_multifile`: 3-file bug fix at `15% / 50% / 85%` depth | **PASS (`38/38` hidden `unittest`)** | **`92.46`** (`4,052` out tok) | `0.0 MiB` |
| **Exact `BF16` (Default)** | `64,462` (`64K`) | `doc_reconciliation`: 4-hop `ADR-01..04` (`10%–90%` depth) | **PASS (`5/5` fields)** | **`73.61`** | `0.0 MiB` |
| **Exact `BF16` (Default)** | `261,591` (`256K`) | `doc_reconciliation`: 4-hop `ADR-01..04` (`10%–90%` depth) | **PASS (`5/5` fields)** | **`37.56`** | `0.0 MiB` |
| **Exact `BF16` (Default)** | `260,755` (`256K`) | `coding_multifile`: greedy `temperature=0.0` (`4K` & `8K` cap) | **NOT PASSED** (CoT loop to `length`) | `66.57–81.26` (`105.4` pk) | `0.0 MiB` |
| **Opt-in `int8_g32`** | `64,416` (`64K`) | 6-key exact cryptographic needle retrieval | **PASS (`6/6` exact)** | `60.99` | `0.0 MiB` |
| **Opt-in `int8_g32`** | `261,591` (`256K`) | 4-hop `ADR-01..04` synthesis (`257,850`-tok needle `1/3` pass) | **PASS `5/5` ADR** (`2/3` needle CoT loops) | `24.9` ADR / `20.2` needle | `0.0 MiB` |
| **Opt-in `int8_g32`** | `523,118` (`512K`) | 6-key exact retrieval (eliminating BF16's `1.11 GiB` NVMe spill) | **PASS (`6/6` exact)** | **`23.23` / `29.0` win** | **`0.0 MiB`** |

### 4.4 External Hardware and Weight-Quantized Reference Points

To prevent cross-hardware or cross-precision conflation, Table 4 separates external measurements on different GPUs or requantized weights from the `1× RTX 3090` exact-BF16 results above (`HARD-51` repository agent benchmarks [15] were not executed in this study).

| External Reference System | Weight / KV Format | Measured Regime & Denominator | Reported Rate |
| :--- | :--- | :--- | ---: |
| **Colab `NVIDIA L4` (`24 GB`)** | Native weights, stock `vLLM` + `7`-tok `DSpark` | Median short `T3` (`65,536` window; `6/6` @ `64,234` tok) | `42.10 tok/s` |
| **`RTX 3090` `llama.cpp` (`b13077`)** | Requantized `Q4_K_M` GGUF, `BF16` KV | Median short `T3` (target alone, altered weights) | `76.13 tok/s` |
| **`RTX 3090` `llama.cpp` + `DFlash2`** | Requantized `Q4_K_M` + `DFlash2` drafter | Median short `T3` (`1/2` cold `64K` JSON hit cap `0/6`, cached `6/6`) | `92.72 tok/s` |
| **Published `RTX 5090` (`Lotar v6h`)** | Blackwell `SM_120` TensorFold recipe [13] | Short `256`-tok `T3` (`230.9 tok/s`); engine rate @ `64K` in `256K` win (`18,524` prefill) | `230.9` / `341 tok/s` |

---

## 5. Limitations, Negative Controls, and Failure Modes

1. **PCIe Synchronous Fault Latency Beyond `128K`.** Inside VRAM ($\le 128\text{K}$), decode exceeds `100–197 tok/s`. Once active working sets spill into Tier-1 RAM and Tier-2 NVMe, per-step PCIe stall rises from `1.55 ms` (`256K`) to `5.10 ms` (`512K`), `6.86 ms` (`1M`), and `11.59 ms` (`2M`), multiplied across `8` global visits per speculative verify step (`14.67 tok/s` average at `1M`, `8.32 tok/s` at `2M`). Overlapping asynchronous page faults across the five intervening local sliding-window layers is not yet implemented.
2. **Greedy `256K` Multi-File Coding Chain-of-Thought Loop.** Although `256K` `coding_multifile` (`260,755` tokens) sustained `66.57 tok/s` (`4,096` output cap) and `81.26 tok/s` (`8,192` cap, `105.4 tok/s` engine window peak) with `0.0 MiB` NVMe, greedy `temperature = 0.0` decoding entered a reasoning repetition loop until `finish_reason = length` and is recorded strictly as a non-pass.
3. **Why Opt-In `int8_g32` Is Not the Default.** While `int8_g32` eliminated all `1.11 GiB` of `512K` NVMe writes (`6/6` exact at `23.23 tok/s`), logit deviations below `0.004` interacting with `Inkling`'s native-`NVFP4` NoPE layers caused chain-of-thought self-doubt loops on two of three `256K` needle runs (`0/6` due to `finish_reason = length` at `1,024` and `2,048` output caps, even after recalling the target string in reasoning). In addition, pinning `17.0 GiB` of `int8_g32` Tier-1 pages inside a `31.0 GiB` WSL2 VM approaches Linux's `~26 GiB` `shared` memory limit (`>= 44–48 GiB` host RAM or `128 GB` unified-memory `MXFP8` platforms are recommended for large pinned Tier-1 pools).
4. **Two-Million-Token Stretch Boundary (`5/6`, `83.3%`).** At `2,092,163` tokens (`2×` trained `max_position_embeddings`), the server booted, prefilled (`1,111 tok/s`), and retrieved `KEY_0` (`1.92M` tokens back) through `KEY_4` (`585K` tokens back) with `0` OOMs, but missed `KEY_5` at depth `0.88`. Under our pre-declared `Phase 0` lock rule (`6/6` exact), `1M` is the verified lock and `2M` is reported solely as an operational stretch.
5. **Multi-Tenant Graph Trade-Off.** Setting `max_num_seqs > 1` shares the VRAM slab and pinned RAM arena safely across isolated per-request page tables (`24/24` on `2×32K`), but disables `PIECEWISE` local-window CUDA graph capture (`48` eager breaks).

---

## 6. Conclusion

On a single `24 GB` `NVIDIA GeForce RTX 3090`, reclaiming `1.70 GiB` of weight-side and embedding VRAM without altering tensor bits, capturing `40` local sliding-window visits inside `8`-break `PIECEWISE` CUDA graphs with a `256-byte` FP32 RoPE `DSpark` speculator, and paging exact `bfloat16` global KV blocks across a `2.0 GiB` VRAM slab, inclusive pinned RAM, and write-once `2 MiB` `O_DIRECT` NVMe superpages extends `Inkling-2-Mini-Derisked` from a `~69K` stock `vLLM` OOM ceiling to **`197.55 tok/s` dense `128K`**, **`51.42 tok/s` zero-NVMe `256K` (`5/5` 4-hop synthesis)**, and a **locked `6/6` `1,035,134`-token (`1M`) exact-BF16 context (`0` OOMs)**. Recording both the working `1M` exact-BF16 stack and the exact failure boundaries of `256K` greedy coding, `int8_g32` NoPE sensitivity, and `2M` extrapolation provides a reproducible engineering baseline for single-workstation long-context deployment.

---

## Availability

The complete `38`-file `Apache-2.0` implementation—including `Phase1LosslessWorker`, `Phase3SparsePagedWorker`, fixed-width CUDA scale loaders (`inkling_fixed_scale_loader.cuh`), `SM_86` split-K Triton paged attention (`inkling_triton_paged_attn.py`), `FPS-L2` + outward-FP16 Haar GPU page index (`inkling_page_index.py`), three-tier exact-BF16 pager (`inkling_exact_bf16_pager.py`), reversible `vLLM 0.35.0` patch script (`apply_vllm035_inkling_patches.py`), `AUTO_GEAR=1` launcher (`launch_inkling_1m.sh`), real-workload coding/ADR benchmark (`run_coding_long_bench.py`), and `191` unit tests—is publicly available at https://github.com/mattmre/inkling-1m-exact-bf16, with archival manuscript, PDF, BibTeX, and machine-readable `RTX 3090` benchmark ledgers in `releases/2026-12-09_small-gpu-1m-exact-bf16/` of https://github.com/mattmre/USAXSI-Public-Research.

---

## Ethics

All experiments executed locally on a single consumer `RTX 3090` workstation using publicly released open-weight model checkpoints (`Inkling-2-Mini-Derisked`) and synthetic cryptographic retrieval, multi-file Python bug-repair, and architecture-decision prompts. No private user records or proprietary customer datasets were processed. Reporting negative controls—including greedy `256K` chain-of-thought looping, `int8_g32` perturbation sensitivity on quantized-expert NoPE layers, and `2M` out-of-distribution recall drop—prevents overclaiming single-GPU serving capabilities.

---

## References

1. Thinking Machines Lab (2026). Inkling-2-Mini Architecture, Native Looped Sliding/Global Schedule, and Probabilistic DSpark Speculation (`Inkling-2-Mini-Derisked` checkpoint revision `c352150a`, Blackfrost release).
2. Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention (`vLLM`, evaluated at `v0.35.0` commit `130bbe3e`). *Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP 2023)*, pp. 611–626.
3. Humming Contributors (2026). `humming-kernels` (`v0.1.20`): Mixed-Precision `NVFP4`/`MXFP8` MoE Expert GEMM Kernels for NVIDIA GPUs.
4. Tillet, P., Kung, H. T., & Cox, D. (2019). Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations (`v3.8.0`). *Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL 2019)*, pp. 10–19.
5. Ansel, J., Yang, E., He, H., et al. (2024). PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation (`torch 2.14.0+cu130`). *Proceedings of ASPLOS 2024*.
6. Dao, T. (2024). FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. *International Conference on Learning Representations (ICLR 2024)*, arXiv:2307.08691.
7. Ye, Z., Chen, L., Lai, R., Lin, W., Zhang, Y., Wang, S., Chen, T., Kasikci, B., Grover, V., Krishnamurthy, A., & Ceze, L. (2025). FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving. *Proceedings of Machine Learning and Systems (MLSys 2025)*, arXiv:2501.01005.
8. Gerganov, G., & `llama.cpp` Contributors (2026). `llama.cpp` Inference of LLaMA and Open-Weight Models in Pure C/C++/CUDA (evaluated at build `b13077`, commit `9b2d8001`; `Q4_K_M` GGUF by `freakyskittle`).
9. Tang, J., Zhao, Y., Zhu, K., Xiao, G., Kasikci, B., & Han, S. (2024). Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference. *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*, arXiv:2406.10774.
10. Xiao, G., Zhang, P., Han, C., Xiao, G., Lin, Y., Zhang, Z., Liu, Z., & Han, S. (2024). InfLLM: Training-Free Long-Context Extrapolation for LLMs with an Efficient Context Memory. *Advances in Neural Information Processing Systems (NeurIPS 2024)*, arXiv:2402.04617.
11. Sun, H., Chang, L.-W., Bao, W., Zheng, S., Zheng, N., Liu, X., Dong, H., Chi, Y., & Chen, B. (2024). ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference. *arXiv preprint arXiv:2410.21465*.
12. Cheng, Y., Liu, Y., Ji, K., et al. (2024). LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference. *Open-Source Technical Specification and Reference System*.
13. Lotar, & MiaAI-Lab (2026). `inkling-2-mini-rtx` (`v6h`, commit `d1f21853`): Blackwell `SM_120` TensorFold Serving Recipes and RTX 5090 Benchmarks.
14. USA Nexus Super Intelligence (XSI) (2026). `inkling-1m-exact-bf16`: Unmodified Checkpoint and Three-Tier Exact-BF16 Long-Context Serving for `Inkling-2-Mini` on `24 GB` GPUs (`Apache-2.0`). GitHub repository: https://github.com/mattmre/inkling-1m-exact-bf16.
15. Scale AI (2026). `SWE-bench_Pro-os` (`HARD-51` Evaluation Task Specification, commit `66f92766`).
