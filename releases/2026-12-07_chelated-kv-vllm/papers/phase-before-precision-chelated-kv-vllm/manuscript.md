# Phase Before Precision: Zero-Metadata Pre-RoPE Key-Phase Correction, Frozen SQNR Routing, and 2.69-Bit E8 Lattice PagedAttention for vLLM

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Completed & Published:** 2026-12-07  
**Release Cohort:** `2026-12-07_chelated-kv-vllm`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/phase-before-precision-chelated-kv-vllm/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research

---

## Abstract

Low-precision key-value (KV) cache quantization is widely deployed to increase concurrent serving capacity on memory-bound GPUs, yet standard `FP8 E4M3` KV caches suffer severe accuracy collapse on `Qwen2.5`-lineage grouped-query transformers (for example, `0/164` on continuous-decode `HumanEval+` and `13.75%` on 32K RULER for `Qwen/Qwen2.5-7B-Instruct`, as well as `0/48` on 32K retrieval under dynamic per-token-head FP8 scaling), while sub-3-bit vector-quantized codecs face latency, long-output drift, and multi-tenant scheduling trade-offs. Across paired live serving experiments on `NVIDIA L4` (`SM_89`), `A100` (`SM_80`), and `RTX PRO 6000 Blackwell` (`SM_120`) GPUs running unmodified `vLLM 0.34.0`, we identify the geometric mechanism behind FP8 KV collapse, derive an exact zero-metadata CUDA register correction, evaluate a frozen peak-SQNR routing threshold across 15 unseen models spanning 13 architecture families, and benchmark a fused 2.69-bit $E_8$ lattice PagedAttention backend against built-in `vLLM 0.34.0` 3-bit baselines.

First, probing pre- versus post-RoPE frequency bands across 96 disjoint documents spanning six model families reveals that deterministic Rotary Position Embedding (RoPE) rotation of a stationary pre-RoPE key mean $\mu_{\text{pre}}$ accounts for `56.76%–84.02%` of post-RoPE page-mean variance, and that learned RMSNorm QK-Norm weights (`max = 34.0` on `Qwen3-8B`) amplify $\max|\mu_{\text{pre}}|$ by `5.08×` (`35.48 -> 180.27`). Because $R(t) \in SO(D)$ is orthogonal, subtracting $R(t)\mu_{\text{pre}}$ prior to FP8 quantization and folding the scalar bias $\langle R(t)^{-1} q_s, \mu_{\text{pre}} \rangle$ directly inside CUDA registers via a CTA-uniform Dual-Row Ozaki and 48-bit Knuth `TwoSum` split requires **`0.000` bits per token of KV metadata** (only a static `28–168 KiB` per-model FP16 buffer). The paged CUDA kernel compiles with zero register spills across `sm_80..sm_120`, bounds maximum deviation against exact FP64 attention logits to `1.001e-4` (`~13` FP32 ULPs) across a 116-layer multi-family audit (and `7.64e-4`, or `0.78` FP32 ULPs near `-12,450`, on 28-layer `Qwen2.5-7B` at 32K), restores `Qwen2.5-7B` `HumanEval+` from `0/164` to `125/164` (`+76.22 pp`, exact McNemar $p = 4.70 \times 10^{-38}$), and clears two-sided `(-3.0, +3.0) pp` BF16 equivalence across a `24,768`-inference `4K–16K` live `vLLM` study (`-0.02 pp` fractional mean difference on `Qwen2.5-7B`, `-0.65 pp` on `Llama-3.1-8B`). Conversely, static per-tensor KL-calibrated FP8 clipping (`164.2×` lower 2K calibration KL) matches BF16 at 4K (`+0.86 pp`) yet degrades sharply at 8K (`-5.56 pp`, strict-match McNemar $p = 5.04 \times 10^{-14}$) and 16K (`-6.12 pp`, $p = 2.78 \times 10^{-15}$; `-11.34 pp` on multi-hop variable tracking, $p = 2.89 \times 10^{-11}$; pooled strict-match $p = 7.93 \times 10^{-20}$), illustrating how short-context proxy calibration fails to transfer to longer contexts [11].

Second, simplifying earlier six-model calibration trends into a single frozen rule (`peak per-layer FP8 SQNR gain >= 15.0 dB` on 4,096 disjoint `WikiText-103` tokens) and evaluating out-of-sample on a census of 15 unseen models across 13 families (`4,320` live `vLLM` runs) yields `93.33%` classification accuracy (`14/15`, `0` false negatives, `91.67%` specificity, `100%` cross-corpus agreement). Across all 12 non-`Qwen2.5` families, 11 remain accurate on calibrated stock FP8 (`-1.98 pp` to `+3.02 pp` vs. BF16), while `GLM-4-9B-0414` (evaluated via a standalone partial-interleaved RoPE hook) exhibits a moderate `-6.15 pp` stock-FP8 drop (`95% CI [-11.88, -1.04]`, strict McNemar $p = 0.125$) that key-phase correction recovers by `+7.60 pp` ($p = 0.03125$); conversely, forcing centering onto isotropic `Hermes-3-Llama-3.1-8B` degrades accuracy by `-8.23 pp`. Under HBM-bound `c = 16` multi-tenant oversubscription on `A100-40GB`, enabling key-phase-corrected FP8 increases completed SLA workflows per GPU-hour by `+116.12%` at `2×` working-set ratio and `+147.73%` at `4×` working-set ratio (`-53.7%` to `-59.6%` cost per 1,000 completed sessions), whereas stacking asynchronous disk KV offloading onto `3.8K`-token prompts reduces marginal throughput by `-38.99%` (`95% CI [-65.23%, -11.62%]`) at `2×` and `-38.98%` point estimate (`95% CI [-78.57%, +69.02%]`) at `4×`.

Third, on `RTX PRO 6000 Blackwell` (`98 GB`, `SM_120`, `Qwen2.5-Coder-32B-Instruct-AWQ`), our fused `2.69-bit` asymmetric $E_8$ lattice PagedAttention kernel (`47,981 B/tok`) provides `6.12×` BF16, `2.82×` FP8, and `1.39×` built-in `vLLM 0.34.0` `turboquant_3bit_nc` physical KV capacity (`1.47M` tokens in `65.7 GiB`), preserves `94.00%` 32K RULER accuracy (`-0.33 pp` vs. BF16 `94.33%` at `5.54×` single-pass prefill pool), and achieves `1.66×` higher multi-tenant decode throughput than `turboquant_3bit_nc` (`87.5` vs. `52.8 tok/s`) at `590K–786K` aggregate tokens where FP8 thrashes (`13.0–14.8 tok/s`). Finally, streaming the real safetensors weights of all 10 `HEAD_DIM = 256` gated attention layers of hybrid `Qwen4-35B-A3B` (`partial_rotary_factor = 0.25`, post-`k_norm`) in exact FP64 single-softmax shows that per-head `k_norm` bounds $\max|\mu_{\text{pre}}| = 4.302$ and that simulated uncentered block-16 `NVFP4` already achieves `0.0004951` nats attention KL (`0.9992` output cosine), establishing where pre-RoPE centering provides no material gain on per-head normalized hybrid backbones.

---

## 1. Introduction

Memory capacity and memory-bandwidth ceilings govern the economics of long-context Large Language Model (LLM) serving. In paged serving engines such as `vLLM` [6] and `FlashInfer` [15], reducing KV cache precision from `BF16` (`16.0` bits per dimension, `bpd`) to `FP8 E4M3` (`8.0 bpd`) doubles the allocatable token pool inside high-bandwidth GPU memory (HBM), delaying prefix-cache evictions and preemption cascades under concurrent multi-tenant load. Pushing further into sub-4-bit vector and lattice quantization (`2.69–3.125 bpd`) expands resident KV capacity by `5.3×–6.1×` over `BF16`, enabling million-token multi-tenant working sets on a single GPU.

In practice, deploying low-precision KV codecs across heterogeneous open-weight backbones exposes three concrete failure modes:

1. **Severe `FP8` KV Collapse on Biased-GQA Backbones.** On `Qwen/Qwen2.5-7B-Instruct`, enabling `vLLM`'s `FP8 E4M3` KV cache—whether unit-scale, per-layer calibrated, statically KL-clipped on short calibration sequences, or dynamically scaled via `--kv-cache-dtype fp8_per_token_head`—causes severe generation failure (`0/164` on continuous-decode `HumanEval+` [7], `13.75%` on 32K RULER [4], and `0/48` under `fp8_per_token_head`). Deeper `64`-layer `Qwen2.5-Coder-32B-Instruct-AWQ` models with moderate per-channel biases ($\max|\mu_{\text{pre}}| = 31.56$) likewise drop `-16.67 pp` on repository patch repair (`27.78%` vs. `44.44%` BF16) under 64-layer calibrated stock FP8, whereas `Meta-Llama-3.1-8B-Instruct`, `Mistral-7B-Instruct-v0.3`, and `Phi-4` run on the identical `FP8` backend without loss.
2. **Short-Context Proxy Failure and Confounded System Stacks.** Evaluating LLM research agents across 48 expert-verified ML tasks, *FantasticML* (Lyu et al., 2026) [11] documents that candidate methods tuned on small or short-horizon proxies frequently fail to transfer to full target settings (§5.3 of [11]), and observes in expert reviews that many multi-part designs exhibit breadth without diagnosing why existing baselines fall short, whereas stronger submissions probe the trained model and isolate component contributions (§5.2 of [11]). Both hazards arise directly in inference systems: a static KL-optimized FP8 clipping schedule that reduces 2K-token calibration KL divergence by `164.2×` matches BF16 at `4K` (`+0.86 pp`) before failing across `8K–16K` ($p = 2.78 \times 10^{-15}$ at `16K`; `4K–16K` pooled strict-match $p = 7.93 \times 10^{-20}$), and adding disk KV paging atop in-VRAM compression reduces net multi-tenant throughput when prompt prefill recomputation outpaces local storage I/O.
3. **Sub-4-Bit Centering Granularity vs. Prefill/Decode Cost.** At `2.4–3.5 bpd`, structured root lattices ($D_4$ and $E_8$) offer optimal packing and quantization second moments in 4 and 8 dimensions [2], while **SealKV** (Yang et al., 2026) [14] demonstrates accurate `2.41–4.41 bpd` (`3.63×–6.6×`) KV compression by combining a Randomized Hadamard Transform, `16`-token Sealed-Block Mean Subtraction (`+0.25 bpd`), short-window trellis coding, and a `384`-token BF16 protection frame (incurring a `24%–27%` TTFT prefill increase on H200). Coarse 64-token page means avoid trellis prefill overhead (`~1%` encode cost), but drift on long-output reasoning and multi-turn patch repair.

This paper reports four empirical and systems contributions together with five explicit negative-control boundaries (§6):

- **Pre-RoPE Key-Phase Attribution and `0.000 bpd` Register Folding (§3).** Across 96 disjoint documents and six model families, `56.76%–84.02%` of post-RoPE key page-mean variance stems from planar RoPE rotation of a stationary pre-RoPE channel offset $\mu_{\text{pre}}$. Exploiting $R(t)^\top = R(t)^{-1}$, we subtract $R(t)\mu_{\text{pre}}$ before quantization and fold $\langle R(t)^{-1}q_s, \mu_{\text{pre}} \rangle$ in CUDA registers via a CTA-uniform Dual-Row Ozaki and 48-bit Knuth `TwoSum` split [5, 12] at zero per-token KV metadata cost.
- **Frozen `15.0 dB` Census Across 15 Unseen Models From 13 Families (§5.2).** Freezing a single `15.0 dB` peak-layer SQNR rule prior to testing 15 unseen models (`4,320` live `vLLM` runs), we measure `93.33%` routing accuracy (`0` false negatives), confirm native compiled CUDA need is concentrated in `Qwen2.5`-lineage biased-GQA models (`-51` to `-56 pp` stock-FP8 drop) alongside a moderate `-6.15 pp` drop on partial-RoPE `GLM-4-9B-0414` (`+7.60 pp` recovery, $p = 0.03125$), and show that unnecessary centering degrades isotropic `Hermes-3-Llama-3.1-8B` by `-8.23 pp`.
- **Three Zero-Spill Multi-Architecture Paged CUDA Extensions and `2.69-Bit` $E_8$ PagedAttention (§4, §5.4).** We release three zero-spill paged-attention CUDA extensions (`_inv4_v2_cuda`, `_e8_paged_cuda`, `_d4_q16_smem_lut_cuda`) targeting `sm_80..sm_120` (including a 4-instruction branchless `SM_80` `FP8 E4M3 -> FP16x2` converter that accelerates `A100` `B=40` decode `2.30×`), achieving `6.12×` BF16 capacity and `1.66×` higher capacity-bound decode throughput than `vLLM 0.34.0`'s `turboquant_3bit_nc`.
- **Hybrid `Qwen4-35B-A3B` FP64 `HEAD_DIM = 256` Audit and Five Scope Limits (§5.5, §6).** We evaluate real streamed QSA weights of `Qwen4-35B-A3B` (`30` Gated DeltaNet + `10` QSA layers, `partial_rotary_factor = 0.25`) in exact FP64 single-softmax and document five negative controls: short-context KL clipping, `< 20%` utilization lattice overhead, long-output coarse-page $D_4$ drift, chunked-prefill continuation routing, and micro-batch reduction noise floors (`0.1123` nats KL between micro-batches `128` and `2048`).

---

## 2. Related Work

### 2.1 Outlier-Aware KV Cache Quantization and Block Mean Subtraction

**KIVI** (Liu et al., 2024) [9] quantizes keys per channel and values per token to 2 bits with a full-precision residual window, storing per-group scale and zero-point metadata alongside quantized pages, while **CacheGen** (Liu et al., 2024) [8] compresses KV tensors into quantized bitstreams for storage and network streaming. **KVQuant** (Hooper et al., 2024) [3] noted that RoPE [13] mixes high-magnitude key channels across positions, motivating pre-RoPE non-uniform quantization paired with `1%` sparse FP16 outlier storage. Orthogonal rotation methods—**QuaRot** (Ashkboos et al., 2024) [1] and **SpinQuant** (Liu et al., 2025) [10]—apply Hadamard or learned orthogonal transforms to equalize channel variance; however, because any $H \in O(D)$ preserves Euclidean norm $\|H\mu_{\text{pre}}\|_2 = \|\mu_{\text{pre}}\|_2$, rotating a `415`-unit pre-RoPE additive translation redistributes DC energy across channels rather than removing it.

**SealKV** (Yang, Dao, Netravali, Saha, & Balın, 2026) [14] combines Randomized Hadamard Transforms, `B = 16` Sealed-Block Mean Subtraction (`BMS`, quantizing each 16-token channel mean to INT4 `+0.25 bpd` and absorbing mean-rounding error into the residual), short-window `L = 10` CPTC Viterbi trellis coding (`K4V4 = 4.41 bpd / 3.63×`, `K4V2 = 3.41 bpd / 4.7×`, `K2V2 = 2.41 bpd / 6.6×`), and a `384`-token BF16 protection frame (`128` prefix sinks + `256` recent tokens), trading `+24%–27%` TTFT overhead on H200 for high 2–4 bit fidelity. Our `FP8` pre-RoPE phase-folding kernel targets a distinct point on the design Pareto curve: where `FP8` (`8.0 bpd`, `2.0×` capacity) collapses due to a stationary pre-RoPE bias $\mu_{\text{pre}}$, analytical inverse-RoPE query folding eliminates the bias with **`0.000 bpd` per-token metadata** and `~1%` prefill cost, while our `2.69-bit` $E_8$ PagedAttention kernel targets `1.66×` faster capacity-bound decode than `vLLM 0.34.0`'s `turboquant_3bit_nc` without Viterbi prefill encoding.

### 2.2 Error-Free Transformations and Root-Lattice Decoding

Accumulating $\langle q_s, R(t) r_t \rangle + \langle R(t)^{-1} q_s, \mu_{\text{pre}} \rangle$ in FP16 Tensor Core instructions when $|\mu_{\text{pre}}| \in [180, 430]$ produces severe floating-point cancellation ($> 10^{-2}$ logit error). **Ozaki et al. (2012)** [12] introduced error-free matrix-multiplication splits built on **Knuth's `TwoSum`** [5]. Gating a 48-bit `TwoSum` split behind a CTA-uniform magnitude predicate preserves full 3-CTA/SM occupancy on `> 90%` of layers while maintaining strict FP64 logit parity on high-offset layers. For sub-3-bit vector quantization, **Conway and Sloane** [2] gave exact nearest-lattice-point decoders on $D_4$ and the 8D Gosset root lattice $E_8$, which we embed directly into `vLLM` paged warp tiles via shared-memory lookup tables.

### 2.3 Verification Rigor, Proxy Transfer, and Measurement Floors

**FantasticML** (Lyu, Fu, Li, et al., 2026) [11] underscores three evaluation pitfalls across empirical ML benchmarks: (1) proxy metrics measured at reduced horizon or scale often fail at target scale (§5.3 of [11]); (2) progress scoring must account for a baseline measurement noise floor $f$ (§4, Eq. 1 of [11]); and (3) diagnosing failure mechanisms and isolating components avoids attributing gains to un-ablated side components (§5.2 & App. D of [11]). We enforce zero 64-gram overlap between calibration and evaluation prompts, quantify same-checkpoint batch-reduction KL floors, freeze our `15.0 dB` routing threshold prior to the 15-model census, and use `2×2` factorials to separate in-VRAM compression from disk paging.

---

## 3. Mathematical Formulation and Zero-Metadata Register Folding

### 3.1 Pre-RoPE DC Offset Rotation Under `FP8 E4M3`

Consider attention layer $\ell$ and KV head $h \in \{1, \dots, H_{\text{kv}}\}$ with head dimension $D = 2m$. Let $k_{\text{pre}, t}^{(\ell, h)} \in \mathbb{R}^D$ denote the key vector immediately prior to rotary embedding (after `k_proj`, or after `k_norm` when QK-Norm is present). Standard architectures pair coordinates either in **NeoX half-split order** $(j,\; j + m)$ (`Qwen`, `Llama`, `Mistral`, `Phi`, `Yi`, `Falcon3`) or **interleaved even-odd order** $(2j,\; 2j+1)$ (`GLM-4`). Writing $(u_j, v_j)$ for the $j$-th rotary coordinate pair, $R(t) = \bigoplus_{j=0}^{m_{\text{rot}}-1} R_{\theta_j}(t) \oplus I_{D - 2m_{\text{rot}}} \in SO(D)$ applies planar rotation $R_{\theta_j}(t) = \bigl(\begin{smallmatrix}\cos(t\theta_j) & -\sin(t\theta_j)\\ \sin(t\theta_j) & \cos(t\theta_j)\end{smallmatrix}\bigr)$ at frequency $\theta_j = \text{base}^{-2j/(2m_{\text{rot}})}$.

Decomposing $k_{\text{pre}, t}^{(\ell, h)} = \mu_{\text{pre}}^{(\ell, h)} + r_{\text{pre}, t}^{(\ell, h)}$ where $\mu_{\text{pre}}^{(\ell, h)} = \mathbb{E}_{t \in \mathcal{C}}[k_{\text{pre}, t}^{(\ell, h)}]$ is estimated over 4,096 disjoint tokens, the post-RoPE key is $k_t^{(\ell, h)} = R(t)\mu_{\text{pre}}^{(\ell, h)} + R(t)r_{\text{pre}, t}^{(\ell, h)}$. Because `FP8 E4M3` has **3 mantissa bits** (`ULP = 32.0` on $[256, 512)$), a carrier amplitude $|\mu_{\text{pre}}| = 415.25$ (`Qwen2.5-7B`) or `180.27` (amplified `5.08×` from `35.48` by `Qwen3-8B`'s `k_norm.weight` up to `34.0`) rounds small semantic residuals into quantization noise under any multiplicative scale.

**Table 1: Multi-Family Pre-RoPE Phase-Drift Attribution (`96` Disjoint Documents Across `6` Backbones).**

| Backbone (`k_proj.bias` / `QK-Norm`) | Disjoint Docs | RoPE Phase Variance Share (`95% CI`) | Mid/High-Freq `band1` Share | Peak $|\mu_{\text{pre}}|$ | Static $\mu_{\text{pre}}$ Buffer (`FP16`) | Unit-Scale `FP8` Key SQNR Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-7B-Instruct` (`True` / No) | `12 × 32K` | **`84.02%`** `[82.21, 85.88]` | `96.47%` | **`415.25`** | `28.0 KiB` | **`+19.22 dB`** (`32.05 -> 51.27`) |
| `Meta-Llama-3.1-8B-Instruct` (`False` / No) | `12 × 32K` | **`70.63%`** `[68.85, 72.11]` | `95.63%` | `27.88` | `64.0 KiB` | `+4.71 dB` |
| `mistralai/Mistral-7B-Instruct-v0.3` (`False` / No) | `24 × 8K/16K` | **`74.26%–76.03%`** | `95.92%–96.08%` | `16.55` | `64.0 KiB` | `+4.69 dB` |
| `Qwen/Qwen3-8B` (`False` / **Yes**) | `16 × 4K` | **`56.76%`** `[54.13, 59.50]` | `94.50%` | **`180.27`** | `72.0 KiB` | `+3.45 dB` (`+8.46 dB` vs. static ch.) |
| `meta-llama/Llama-3.2-3B-Instruct` (`False` / No) | `16 × 4K` | **`73.14%`** `[70.96, 75.43]` | `95.84%` | `< 50.0` | `56.0 KiB` | `+4.63 dB` |
| `google/gemma-2-9b-it` (`False` / No) | `16 × 4K` | **`74.31%`** `[71.57, 76.94]` | `86.98%` | `< 50.0` | `168.0 KiB` | `+2.92 dB` |

### 3.2 Exact Zero-Metadata Inverse-RoPE Query Folding

Let $\widehat{k}_{\text{res}, t} = s_K \cdot Q_{\text{FP8}}\!\left((k_t - R(t)\mu_{\text{pre}})/s_K\right)$ denote the quantized centered key residual stored in `FP8 E4M3` (`1.0` byte/dim, **`0.000 bpd` metadata**, with quantization error $\varepsilon_{\text{quant}, t} = \widehat{k}_{\text{res}, t} - R(t)r_{\text{pre}, t}$), where $s_K$ is calibrated on centered residuals (`Qwen2.5-7B` layer-0 $s_K$ drops `19.44×` from `0.7737` to `0.0398`, and peak $|K|$ drops `29.16×` from `422.0` to `14.47`). Using $R(t)^\top = R(-t)$, the attention pre-softmax dot product for rotated query $q_s$ (with rotary coordinate pairs $(q_{s, u_j}, q_{s, v_j})$) reconstructs as:

$$\langle q_s, k_t \rangle = \langle q_s, \widehat{k}_{\text{res}, t} \rangle - \langle q_s, \varepsilon_{\text{quant}, t} \rangle + \sum_{j=0}^{m_{\text{rot}}-1} \Big( A_{s,j} \cos(t\theta_j) + B_{s,j} \sin(t\theta_j) \Big) + C_{s, \text{pass}},$$

where $A_{s,j} = q_{s, u_j}\mu_{\text{pre}, u_j} + q_{s, v_j}\mu_{\text{pre}, v_j}$ and $B_{s,j} = q_{s, v_j}\mu_{\text{pre}, u_j} - q_{s, u_j}\mu_{\text{pre}, v_j}$ are precomputed once per query token $s$ outside the KV page loop, and the non-rotary pass-through sum $C_{s, \text{pass}} = \sum_{d \notin \text{rot}} q_{s,d}\mu_{\text{pre}, d}$ is independent of key position $t$ and cancels identically under softmax shift invariance.

### 3.3 CTA-Uniform Dual-Row Ozaki + 48-Bit Knuth `TwoSum` Precision Guard

In `chelated_kv/csrc/inv4_v2_cuda.cu` (`128D` NeoX layout, $m_{\text{rot}} = 64$), each CTA evaluates a uniform high-offset trigger $\Gamma_{\text{CTA}} = \max_{g \in \text{GQA}} \sum_{j=48}^{63} (|A_{s,g,j}| + |B_{s,g,j}|)/\sqrt{D} > 150.0$. Below `150.0` (`26/28 = 92.9%` of layers on `Qwen2.5-7B`, `32/32 = 100%` on `Llama-3.1-8B`), 2-limb FP16 Tensor Core accumulation error is bounded by $150.0 \times 2^{-22} = 3.58 \times 10^{-5} \ll 10^{-3}$; above `150.0`, threads switch to a 48-bit Knuth `TwoSum` + `TwoProdAddSum` DC split in registers. Two separate FP64 reference audits verify numerical fidelity: (i) on 28-layer `Qwen2.5-7B` at 32K (`84` non-contiguous paged cases), worst absolute logit error is `7.639e-4` (`0.782` FP32 ULPs at logit `-12,450.13`); and (ii) across `116/116` layers spanning `Llama-3.1-8B` (`32L`), `Qwen3-8B` (`36L`), and `Qwen2.5-14B` (`48L`, `348` paged cases), worst absolute logit error is **`1.001e-4`** (`~13` FP32 ULPs at moderate logit scale, `10×` inside the $10^{-3}$ threshold).

---

## 4. Multi-Architecture Paged CUDA Kernels and 2.69-Bit $E_8$ PagedAttention

### 4.1 Three Zero-Spill Paged CUDA Extensions & Ampere `SM_80` Bit-Shift `FP8`

The released `chelated_kv` package compiles **three** paged-attention CUDA extensions—`_inv4_v2_cuda` (`csrc/inv4_v2_cuda.cu`), `_e8_paged_cuda` (`csrc/e8_paged_attention.cu`), and `_d4_q16_smem_lut_cuda` (`csrc/d4_q16_smem_lut.cu`)—targeting **`sm_80, sm_86, sm_89, sm_90, sm_100, sm_120`** plus `sm_120` PTX. Across all six GPU targets, `ptxas` compilation of these paged-attention kernels reports **`0 B` stack frame, `0 B` spill stores, and `0 B` spill loads** (`164` registers on `sm_80/86/89`, `174` on `sm_90`, `230` on `sm_100`, `232` on `sm_120` for `_inv4_v2_cuda`).

**Ampere `SM_80` Branchless `FP8 E4M3FN -> FP16x2` Converter.** Because Ampere (`__CUDA_ARCH__ < 890`, `A100`) lacks hardware `__nv_cvt_fp8x2_to_halfraw2`, CUDA's software `static_cast<float>(__nv_fp8_e4m3)` fallback bottlenecks high-batch decode (`1.9558 ms/layer` at `B=40, L=5,188`). Shifting two packed unsigned 7-bit `E4M3FN` payloads into `FP16` bit positions in 4 integer operations followed by one `HMUL2(256.0)` instruction accelerates `A100` `B=40` decode **`2.301×`** (`1.9558 -> 0.8499 ms/layer`, `1.15×` of native `BF16` SDPA `0.7393 ms/layer`) and holds `14B/32B` end-to-end `p95` latency overhead to `+1.62%..+2.47%`.

### 4.2 Fused `2.69-Bit` Asymmetric $E_8$ Lattice PagedAttention (`CHELATED_E8_PAGED`)

In `csrc/e8_paged_attention.cu`, 8D key sub-vectors quantize onto the Gosset root lattice $E_8 = D_8 \cup (D_8 + \frac{1}{2}\mathbf{1}_8)$ (`240` minimal norm-2 roots plus origin shell, `1` byte/8D block + shared FP16 page scale) paired with asymmetric value quantization (`2.6875 bpd` effective including page scales, `47,981 B/tok` on 64-layer `Qwen2.5-Coder-32B-AWQ` vs. `135,081 B/tok` for `vLLM` FP8 and `66,465 B/tok` for built-in `vLLM 0.34.0` `turboquant_3bit_nc`). Shared-memory lookup tables reconstruct $E_8$ coset coordinates directly in warp registers during paged decode with `vLLM` V1 `CUDAGraphs` and Automatic Prefix Caching (`APC`) enabled.

---

## 5. Empirical Evaluation

### 5.1 Causal Orthogonalization and Falsification of Static KL-Tuned & Dynamic `FP8`

On `NVIDIA L4` (`Qwen2.5-7B-Instruct`), continuous-decode `INV4_FP8_V2` restores `HumanEval+` (`N = 164`) from `0/164 (0.00%)` to **`125/164 (76.22%)`** (`+76.22 pp`, exact McNemar $p = 4.70 \times 10^{-38}$; BF16 `78.05%`, $p = 0.549$) and 32K RULER (`N = 24`) from `13.75%` to `81.67%` (`+67.92 pp`). Crossing `centering ∈ {OFF, ON}` $\times$ `scale ∈ {raw_scale, recalibrated_residual_scale}` (`N = 60` 32K items inside the identical `INV4_FP8_V2` kernel) confirms pure centering alone (`ON, raw_scale`) lifts mean score from `10.00%` to **`70.67%` (`+60.67 pp`, 95% CI `[+49.00, +72.17]`)**, while aggressive uncentered clipping (`OFF, tight_scale`) reaches `63.17%` (`+53.17 pp`).

To test whether static KL-calibrated per-tensor FP8 clipping on stock FlashInfer can substitute for pre-RoPE centering, we executed **`24,768` live continuous-decode `vLLM 0.34.0` inferences** across **`4K, 8K, and 16K` contexts** (`9,792` paired item rows across `Qwen2.5-7B` and `Llama-3.1-8B` on `A100-SXM4-80GB`, `0` 64-gram collisions across `91.49M` prompt tokens vs. `pg19-test[3]`). Optimizing `19 × 8` static per-layer K/V clipping schedules on 2K `pg19-test[3]` calibration text reduced calibration LM KL by **`164.2×`** (`3.3134 -> 0.0202` nats). Separately, on `NVIDIA L4` at **`32K` context (`N = 48`)**, we evaluated `vLLM 0.34.0`'s dynamic `--kv-cache-dtype fp8_per_token_head` scheme (`TRITON_ATTN` fallback).

**Table 2: Powered `4K–16K` Equivalence (`A100-80GB`) and Separate `32K` Dynamic `FP8` Test (`L4-24GB`) on `vLLM 0.34.0`.**

| Hardware / Model / KV Arm (`Backend`) | Contexts (`Paired N`) | KV Token Pool (`vs. BF16`) | Fractional Mean Score | Strict Exact Match | Fractional `Δ` vs. BF16 (`95% CI`, pp) | Strict-Match McNemar `p` | `±3.0 pp` Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A100` · `Qwen2.5-7B` / `bf16_kv` (`FLASH_ATTN`) | `4K–16K` (`5,184`) | `1,011,712` (`1.000×`) | `79.04%` | `71.37%` | *(ref)* | *(ref)* | ref |
| **`A100` · `Qwen2.5-7B` / `inv4_fp8_v2`** (`INV4_FP8_V2`) | `4K–16K` (`5,184`) | **`2,035,712` (`2.012×`)** | **`79.02%`** | **`70.64%`** | **`-0.02`** `[-1.10, +1.06]` | `0.2382` | **PASS** |
| `A100` · `Qwen2.5-7B` / `kl_clipped_stock_fp8` (`FLASHINFER`) | `4K–16K` (`5,184`) | `1,986,560` (`1.964×`) | `75.44%` | `64.47%` | **`-3.61`** `[-4.91, -2.31]` | **`7.93e-20`** | **FAIL** |
| `A100` · `Llama-3.1-8B` / `bf16_kv` (`FLASH_ATTN`) | `4K–16K` (`4,608`) | `440,320` (`1.000×`) | `71.12%` | `68.42%` | *(ref)* | *(ref)* | ref |
| **`A100` · `Llama-3.1-8B` / `inv4_fp8_v2`** (`INV4_FP8_V2`) | `4K–16K` (`4,608`) | **`883,712` (`2.007×`)** | **`70.48%`** | **`67.47%`** | **`-0.65`** `[-1.65, +0.36]` | `0.1011` | **PASS** |
| `L4` · `Qwen2.5-7B` / `bf16_kv` (`FLASH_ATTN`) | `32K` (`48`) | `70,656` (`1.000×`) | `78.96%` | — | *(ref)* | *(ref)* | ref |
| **`L4` · `Qwen2.5-7B` / `inv4_fp8_v2`** (`INV4_FP8_V2`) | `32K` (`48`) | **`139,264` (`1.971×`)** | **`77.08%`** | — | `-1.88` | `1.0000` | **PASS** |
| `L4` · `Qwen2.5-7B` / `fp8_per_token_head` (`TRITON_ATTN`) | `32K` (`48`) | `137,024` (`1.939×`) | `0.00%` | `0.00%` | **`-78.96`** (`2.76×` slower TTFT) | **`4.66e-10`** | **FAIL** |

**Short-Proxy Transfer Failure Across Context Length.** Stratifying `kl_clipped_stock_fp8` versus `bf16_kv` across the `4K–16K` ladder confirms a sharp proxy breakdown [11]: static KL clipping matches BF16 at **`4K` (`+0.86 pp` fractional mean)**, then degrades to **`-5.56 pp` at `8K`** (`95% CI [-7.74, -3.39]`, strict-match McNemar $p = 5.04 \times 10^{-14}$) and **`-6.12 pp` at `16K`** (`95% CI [-8.36, -3.92]`, strict-match $p = 2.78 \times 10^{-15}$), with multi-hop `vt_counterfactual` dropping **`-11.34 pp`** (strict-match $p = 2.89 \times 10^{-11}$), whereas `inv4_fp8_v2` holds flat (`+0.18 pp` at 4K, `-0.03 pp` at 8K, `-0.21 pp` at 16K). On `Qwen2.5-Coder-32B-Instruct-AWQ` (`N = 72` oracle-localized SWE-bench repair tasks on `A100-80GB`) and `Qwen3-8B` (`384` long-CoT runs with `enable_thinking=True`), `inv4_fp8_v2` resolves **`44.44%` (`32/72`) vs. `43.06%` (`31/72`) BF16** (`+1.39 pp`, `-43.7%` cost/resolved vs. BF16; calibrated stock FP8 `37.50%`) and lifts `Qwen3-8B` thinking accuracy by **`+7.29 pp` (`69.79%` vs. `62.50%` calibrated stock FP8)** while reducing repetition loops by **`-41.67%` (`14.58%` vs. `25.00%`, $p = 0.0414$)**.

### 5.2 Frozen `15.0 dB` Census Across 15 Unseen Models From 13 Families (`4,320` Live Runs)

Simplifying earlier six-model calibration observations into a single scalar threshold—**engage `INV4_FP8_V2` iff peak per-layer FP8 Key SQNR gain on 4,096 disjoint `WikiText-103` tokens satisfies $\Delta\text{SQNR}_{\max} \ge 15.0\text{ dB}$, else bypass to native `FLASHINFER` FP8**—we froze this rule prior to evaluating **15 unseen models spanning 13 distinct architecture families** (`N = 96` paired 4-task RULER prompts/model $\times$ 3 arms = `4,320` live `vLLM` inferences on `A100-40GB`; zero overlap with earlier calibration models). Twelve models with standard `128D` NeoX RoPE executed on the compiled `_inv4_v2_cuda` binary; the three non-`128D`-NeoX architectures (`GLM-4-9B-0414` with `rot = 64/128` interleaved partial RoPE, `Falcon3-7B-Instruct` with `D = 256`, and `SmolLM2-1.7B-Instruct` with `D = 64`) executed via the exact PyTorch reference hook (`apply_inv4_reference_hook` in `chelated_kv/inv4_ops.py`).

**Table 3: Out-of-Sample Census of the Frozen `15.0 dB` SQNR Rule (`15` Unseen Models Across `13` Families, `N = 96`/Arm).**

| # | Unseen Model (`Context`) | Family | `k_bias` / `QK-Norm` / `GQA` | RoPE (`rot/D`, Style) | Peak `ΔSQNR` (dB) | Frozen Route | `BF16` (%) | Cal. Stock `FP8` (`Δ` pp) | `INV4_FP8` (`Δ vs FP8`) | Exec. Path / Class |
| --: | :--- | :--- | :---: | :---: | --: | :---: | --: | --: | --: | :---: |
| 1 | `Qwen2.5-1.5B-Instruct` (`32K`) | `Qwen2.5` | Yes / No / `6` | `128/128`, NeoX | **`+37.10`** | **`INV4`** | `72.29` | `16.67` (**`-55.62`**) | **`71.77` (`+55.10`)** | CUDA / **TP** |
| 2 | `Qwen2.5-Math-7B-Instruct` (`4K`) | `Qwen2.5` | Yes / No / `7` | `128/128`, NeoX | **`+33.92`** | **`INV4`** | `65.21` | `13.75` (**`-51.46`**) | **`65.52` (`+51.77`)** | CUDA / **TP** |
| 3 | `Qwen3-30B-A3B` MoE (`32K`) | `Qwen3-MoE` | No / Yes / `8` | `128/128`, NeoX | **`+19.83`** | **`INV4`** | `80.42` | `83.44` (`+3.02`) | `81.56` (`-1.88`)\* | CUDA / Benign FP |
| 4 | **`GLM-4-9B-0414`** (`16K`) | **`Zhipu-GLM4`** | **Yes / No / `16`** | **`64/128`, Interl.** | **`+18.24`** | **`INV4`** | `78.02` | `71.88` (**`-6.15`**, $p=.125$) | **`79.48` (`+7.60`, $p=.031$)** | Hook / **TP** |
| 5 | `Yi-1.5-9B-Chat-16K` (`8K`) | `01.AI-Yi` | No / No / `8` | `128/128`, NeoX | `+14.63` | `BYPASS` | `82.19` | `81.77` (`-0.42`) | `81.35` (`-0.42`) | CUDA / **TN** |
| 6 | `Qwen3-14B` (`32K`) | `Qwen3-Dense` | No / Yes / `5` | `128/128`, NeoX | `+14.29` | `BYPASS` | `97.50` | `98.23` (`+0.73`) | `97.60` (`-0.63`) | CUDA / **TN** |
| 7 | `Falcon3-7B-Instruct` (`16K`) | `TII-Falcon3` | No / No / `3` | `256/256`, NeoX | `+12.25` | `BYPASS` | `73.75` | `73.33` (`-0.42`) | `73.54` (`+0.21`) | Hook / **TN** |
| 8 | `Granite-3.2-8B-Instruct` (`16K`) | `IBM-Granite3` | No / No / `4` | `128/128`, NeoX | `+11.67` | `BYPASS` | `78.54` | `77.50` (`-1.04`) | `77.71` (`+0.21`) | CUDA / **TN** |
| 9 | `Qwen1.5-7B-Chat` (`16K`) | `Qwen1.5-MHA` | Yes / No / `1` | `128/128`, NeoX | `+11.66` | `BYPASS` | `74.48` | `75.52` (`+1.04`) | `75.10` (`-0.42`) | CUDA / **TN** |
| 10 | **`Hermes-3-Llama-3.1-8B`** (`16K`) | **`Llama-3.1`** | No / No / `4` | `128/128`, NeoX | `+9.39` | `BYPASS` | `76.67` | `74.69` (`-1.98`) | **`68.44` (`-6.25` / `-8.23` BF16)** | CUDA / **TN** |
| 11 | `Phi-4` 14B (`16K`) | `MS-Phi4` | No / No / `4` | `128/128`, NeoX | `+9.08` | `BYPASS` | `91.46` | `91.35` (`-0.10`) | `91.15` (`-0.21`) | CUDA / **TN** |
| 12 | `SmolLM2-1.7B-Instruct` (`8K`) | `HF-SmolLM2` | No / No / `1` | `64/64`, NeoX | `+9.03` | `BYPASS` | `59.48` | `58.96` (`-0.52`) | `59.17` (`+0.21`) | Hook / **TN** |
| 13 | `OLMo-2-1124-7B-Instruct` (`4K`) | `AI2-OLMo2` | No / Yes / `1` | `128/128`, NeoX | `+7.42` | `BYPASS` | `84.79` | `84.48` (`-0.31`) | `84.58` (`+0.10`) | CUDA / **TN** |
| 14 | `OLMo-2-1124-13B-Instruct` (`4K`) | `AI2-OLMo2` | No / Yes / `1` | `128/128`, NeoX | `+7.18` | `BYPASS` | `88.54` | `88.23` (`-0.31`) | `88.44` (`+0.21`) | CUDA / **TN** |
| 15 | `Mistral-Nemo-Instruct-2407` (`16K`) | `Mistral-Nemo` | No / No / `4` | `128/128`, NeoX | `+5.84` | `BYPASS` | `85.10` | `84.90` (`-0.21`) | `84.69` (`-0.21`) | CUDA / **TN** |

*\*On `Qwen3-30B-A3B` MoE, `INV4_FP8_V2` matched BF16 (`+1.15 pp`) and completed 32K evaluation `23.7%` faster (`438.7s` vs. `575.2s`).*

Table 3 establishes three concrete empirical conclusions:
1. **Architecture Scope of Stock-FP8 Degradation:** Catastrophic stock-FP8 collapse (`-51.46` to `-55.62 pp`) occurs strictly in `Qwen2.5`-lineage biased-GQA models, which remain the primary target for the compiled `128D` NeoX CUDA kernel. Across all 12 non-`Qwen2.5` families, 11 show no degradation (`-1.98 pp` to `+3.02 pp` vs. BF16), while `GLM-4-9B-0414` (`k_proj.bias = True`, `GQA = 16`, `+18.24 dB`) shows a moderate `-6.15 pp` mean drop (`95% CI [-11.88, -1.04]`, strict-match McNemar $p = 0.125$) that partial-interleaved key-phase subtraction recovers by `+7.60 pp` ($p = 0.03125$). Additive `k_proj.bias` without GQA (`Qwen1.5-7B-Chat`, `GQA = 1`, `+11.66 dB`) does not degrade (`+1.04 pp`).
2. **Threshold Precision:** On this 15-model census, the frozen `15.0 dB` threshold achieves `14/15` (`93.33%`) accuracy (`3` TP, `11` TN, `1` benign FP, `0` FN), correctly bypassing `Yi-1.5-9B` (`+14.63 dB`) and `Qwen3-14B` (`+14.29 dB`).
3. **Mandatory Auto-Bypass on Isotropic Backbones:** Forcing key-phase subtraction onto isotropic `Hermes-3-Llama-3.1-8B` (`+9.39 dB`) degrades 16K RULER by **`-8.23 pp`** vs. BF16 (`95% CI [-14.27, -2.71]`), demonstrating why low-gain models must bypass centering.

### 5.3 Multi-Tenant HBM-Oversubscribed Goodput & `2×2` Disk-Paging Factorial (`c = 16`, `A100-40GB`)

To isolate in-VRAM compression from disk KV paging, we crossed **Factor B (`INV4_FP8_V2` in-VRAM KV compression)** $\times$ **Factor C (asynchronous `O_DIRECT` + 4 KiB AES-256-GCM disk KV paging)** across three strictly enforced HBM working-set ratios (`1×` fit = `0.95×` BF16 pool; `2×` oversubscribed = `2.13×` BF16 pool; `4×` oversubscribed = `4.27×` BF16 pool; `576` live `c = 16` multi-tenant agentic sessions on `Qwen2.5-7B-Instruct`, holding front-end tool filtering constant across all arms):

**Table 4: `2×2` In-VRAM Compression (`B`) × Disk Paging (`C`) Factorial Under `c = 16` Multi-Tenant Load (`A100-40GB`).**

| HBM Regime (`Active WS / BF16 Pool`) | `BF16` Control (`B0C0`) Succ/GPU-hr (`$/1K`) | `INV4_FP8` Only (`B1C0`) Succ/GPU-hr (`$/1K`) | `BF16 + Disk` (`B0C1`) Succ/GPU-hr (`$/1K`) | `INV4_FP8 + Disk` (`B1C1`) Succ/GPU-hr (`$/1K`) | Marginal `+B` Lift (`LCB95`) | Marginal `+C \| B=1` (`95% CI`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1×` Fit** (`0.95×`, `7.88 GiB` KV) | `3,182.4` (`$0.5185`) | **`3,981.8`** (`$0.4144`) | `1,095.5` (`$1.8404`) | **`5,150.1`** (`$0.3358`)\* | **`+25.12%`** (`+12.91%`) | `+29.3%` (`127/127` saves skipped) |
| **`2×` Oversub** (`2.13×`, `3.50 GiB` KV) | `1,666.8` (`$0.9899`) | **`3,602.4`** (**`$0.4580`**) | `0.0` (`0%` SLA) | `2,197.9` (`$0.8697`) | **`+116.12%`** (**`+58.48%`**) | **`-38.99%`** `[-65.23%, -11.62%]` |
| **`4×` Oversub** (`4.27×`, `1.75 GiB` KV) | `643.4` (`$2.5646`) | **`1,593.8`** (**`$1.0352`**) | `135.1` (`$15.6269`) | `972.5` (`$2.0263`) | **`+147.73%`** (**`+57.64%`**) | `-38.98%` `[-78.57%, +69.02%]` |

*\*At `1×` fit, `B1C1` skips `127/127` disk writes via its `0.70` HBM watermark (`0.0 MiB` disk I/O).*

Comparing only the full stack `B1C1` against `B0C0` (`+31.86%` at `2×`, `+51.15%` point lift at `4×`) would obscure negative marginal disk ROI: the `2×2` factorial proves **in-VRAM `INV4_FP8_V2` (`B1C0`) alone delivers `+116.12%` (`2.16×`) and `+147.73%` (`2.48×`) more completed SLA sessions/GPU-hr**, whereas adding disk paging onto `3.8K`-token prompts significantly *reduces* throughput at `2×` (`-38.99%`, `95% CI [-65.23%, -11.62%]`) and yields a negative `-38.98%` point estimate (`95% CI [-78.57%, +69.02%]`) at `4×` because `A100` recomputes `3.8K` prefill tokens (`~180 ms`) faster than paging `5.8–11.2 GiB` across `~0.5 GB/s` local disk. By contrast, on longer prefixes (`2.71×` oversubscribed open-loop arrivals on `L4` with `145` single-launch batched CUDA scatters), asynchronous disk restore increases completed requests/GPU-hr by `+47.33%` (`4,747.4` vs. `3,222.2 req/hr`) with `3.51×` lower TTFT `p95` (`365.6` vs. `1,283.7 ms`).

### 5.4 `2.69-Bit` $E_8$ Lattice PagedAttention vs. Built-In `vLLM 0.34.0` `turboquant_3bit_nc`

On `NVIDIA RTX PRO 6000 Blackwell` (`97,887 MiB` VRAM, `SM_120`, `Qwen/Qwen2.5-Coder-32B-Instruct-AWQ`, unmodified `vllm==0.34.0` V1 with `CUDAGraphs ON` and `APC ON`), we benchmarked `chelated_asym_2p69` (`CHELATED_E8_PAGED`) and `chelated_q4q2_3p125` against stock `vLLM` `BF16`, `FP8`, `turboquant_3bit_nc`, and `turboquant_k3v4_nc` (stock `octave_k3v3_compact` failed engine core initialization on `SM_120`).

**Table 5: Blackwell `SM_120` Capacity, 32K RULER (`N = 60`), and `590K` Multi-Tenant Crossover (`vLLM 0.34.0`).**

| `vLLM 0.34.0` Arm (`Qwen2.5-Coder-32B-AWQ`) | KV Bytes/Tok | Physical KV Pool (`65.7 GiB`)\* | 32K RULER (`N = 60`, `95% CI` vs. BF16)\* | `590K` WS (`24 × 24.6K`) Peak KV / APC Hit | `590K` WS Agg. Decode (`tok/s`) | `590K` WS TTFT `p95` / ITL `p95` | Modeled `$/1M` (@ `$1.35/hr`) |
| :--- | --: | --: | :---: | :---: | --: | :---: | --: |
| `vllm_bf16_apc` (`FLASH_ATTN`) | `293,888` | `240,128` (`1.00×`) | **`94.33%`** *(ref)* | *(overflows 3.6×)* | — | — | — |
| `vllm_fp8_apc` (`FLASHINFER`) | `135,081` | `522,240` (`2.17×`) | `94.17%` `[-0.83, +0.33]` | `49.71 GiB` / `33.3%` | `14.78` (`1.00×`) | `90.52 s` / `2,234 ms` | `$25.37` |
| `vllm_fp8_apc` + `32 GB` CPU Offload | `134,876` | `522,240` (`2.17×`) | — | `49.64 GiB` / `33.3%` | `14.78` (`1.00×`) | `90.53 s` / `2,234 ms` | `$25.37` |
| `vllm_turboquant_3bit_nc` (stock 3-bit) | `66,465` | `1,061,376` (`4.42×`) | `94.00%` `[-0.83, 0.00]` | `24.47 GiB` / `99.8%` | `52.79` (`3.57×`) | `7.05 s` / `199.1 ms` | `$7.10` |
| `chelated_q4q2_3p125` (`3.125 bpd`) | `55,282` | `1,276,096` (`5.31×`) | — | `20.35 GiB` / `99.8%` | **`80.15` (`5.42×`)** | `4.40 s` / `134.8 ms` | `$4.68` |
| **`chelated_asym_2p69` (`2.69 bpd` $E_8$)** | **`47,981`** | **`1,470,272` (`6.12×`)** | **`94.00%` `[-0.83, 0.00]`** | **`17.66 GiB` / `99.8%`** | **`87.52` (`5.92×` / `1.66×` TQ)** | **`4.04 s` / `123.2 ms`** | **`$4.28`** |

*\*Physical KV pool (`1,470,272` tokens, `6.12×` BF16) is measured under default `--max-num-batched-tokens 8192`; the separate single-pass `--max-num-batched-tokens 32768` 32K RULER run reserves a larger activation workspace (`1,330,624` tokens = `5.54×` BF16 `240,128`, `1.38×` `turboquant_3bit_nc` `961,024`). At `c = 16 × 24.6K` (`393K` simultaneously attending tokens), no arm met the strict `80 ms` ITL wave-level SLA (`123.2 ms` on `chelated_asym_2p69` vs. `199.1 ms` on `turboquant_3bit_nc`).*

At `786,421` aggregate tokens (`32 × 24,576`-token tenants), `vllm_fp8_apc` drops to `12.96 tok/s` (`23.4%` APC hit), while `chelated_asym_2p69` sustains **`87.54 tok/s` (`6.75×` FP8, `1.66×` stock `turboquant_3bit_nc`, `64/64` exact canary recall, `0` cross-tenant leaks)**.

### 5.5 Hybrid Architecture Boundary: `Qwen4-35B-A3B` Real-Weight FP64 `HEAD_DIM = 256` Audit

Auditing all 33 safetensors shards of `Qwen/Qwen4-35B-A3B` (`35.04B` core LM parameters, `2.81B` non-embedding active parameters / `3.83B` including untied input/output vocab tables, plus `20.48B` host-offloaded N-gram Per-Layer Embeddings) confirms `30` linear `GatedDeltaNet` layers paired with **`10` full-attention QSA layers** (`HEAD_DIM = 256`, `GQA = 8`, `partial_rotary_factor = 0.25` -> `rot = 64, pass = 192`, per-head `k_norm[256]`). Streaming the real safetensors weights of all 10 QSA layers on `A100` in exact **FP64 single-softmax** ($1/\sqrt{256}$) across zero-overlap sequences shows:
- Per-head `k_norm` bounds $\max|\mu_{\text{pre}}| = 4.302$.
- Uncentered `vanilla_fp8` achieves `5.385e-5` nats attention KL (`31.510 dB` Key SQNR, `0.9998` output cosine), and simulated uncentered block-16 **`NVFP4` (`nvfp4_sim`, `5,760 B/tok`, `3.56×` smaller than BF16 = `5.36 GiB` at $10^6$ tokens / `5.625 GiB` at $2^{20}$ tokens)** achieves **`4.951e-4` nats attention KL** (`20.501 dB` Key SQNR, `0.9992` output cosine, `1.000` top-512 sparse-indexer block recall; `226.8×` below the `0.1123`-nat same-checkpoint batch-reduction KL variation measured in §6.5).
- Pre-RoPE centering adds only `+0.648 dB` Key SQNR over `vanilla_fp8` (`32.158` vs. `31.510 dB`, `4.141e-5` KL) and `+0.630 dB` over `nvfp4_sim` (`21.131` vs. `20.501 dB`, `4.053e-4` KL), showing pre-RoPE centering is unnecessary on `Qwen4-35B-A3B`. By contrast, on dense un-normed `D = 256` `Falcon3-7B-Instruct` (`rot = 256`, no `k_norm`), `nvfp4_sim` incurs `45×` higher attention KL (`0.0223` nats) and key-phase centering reduces `nvfp4_sim` KL by **`8.69×`** (`+15.73 dB` SQNR, `+17.19 pp` argmax agreement across `N = 64` live tool evaluations). Separately, unbuffered `O_DIRECT` streaming of `Qwen4-35B-A3B`'s `20.48B` N-gram PLE shard reduces Linux page-cache growth `136.7×` (`4.32×` faster cold TTFT).

---

## 6. Limitations and Negative Controls

Five explicit negative controls bound where these methods should and should not be deployed:

1. **Non-Capacity-Bound Short-Context Overhead (`< 20%` KV Utilization).** When working-set KV fits inside `FP8` VRAM (`L = 4,096` on `98 GB` Blackwell or `< 20%` KV pool utilization on `DeepSeek-R1-Distill-Qwen-14B`), native `FlashInfer` `FP8` runs faster than `2.69-bit` $E_8$ (`908.1` vs. `318.7 tok/s` at `B = 32, L = 4,096`) and faster than `INV-4` on low-offset models (`+3.34%` to `+27.7%` GPU-s/correct). Sub-3-bit $E_8$/$D_4$ codecs only outperform `FP8` once active working sets exceed `FP8` capacity (where `D4-2.69` cuts `A100-40GB` 32K long-CoT GPU-s/correct by `-18.92%` vs. calibrated FP8 and `-64.57%` vs. BF16).
2. **Coarse Page-Local $D_4$ Drift on High-Bias Long-Output Generation.** While `2.69-bit` $E_8$ matches BF16 within `-0.33 pp` on 32K retrieval (`94.00%`) and `3.125-bit` `q4+q2` clears prompt-quantized `Llama-3.1-8B` `HumanEval+` (`+1.63 pp`), coarse 64-token page-centered `D4` (`2.69–3.125 bpd`) degrades multi-turn `Qwen2.5-Coder-32B` patch repair (`22.22%` vs. `44.44%` BF16) and high-offset `Qwen3-8B` long-CoT reasoning (`56.25%` vs. `69.79%` `INV4_FP8_V2`, `-13.54 pp`, doubling repetition loops to `29.17%`, $p = 0.0066$), where finer block-level centering (`B = 16` in *SealKV* [14]) or `8.0 bpd` `INV4_FP8_V2` is required.
3. **Chunked-Prefill Continuation Overhead (`--max-num-batched-tokens 8192`).** Under `vLLM`'s default `8,192`-token chunked-prefill split, cold `24K` prompts divide into three continuation chunks routed through the paged decode kernel (`944.0 s` cold population vs. `158.8 s` for `turboquant_3bit_nc`), requiring `--max-num-batched-tokens 32768` single-pass prefill to avoid continuation-chunk decode overhead.
4. **Blackwell `SM_120` Single-Token Decode Overhead & `128D` NeoX Compiled Kernel Scope.** On `RTX PRO 6000 Blackwell`, `INV4_FP8_V2` lowers 32K–64K cold TTFT `p95` by `-3.46%` to `-5.20%` vs. FlashInfer XQA, but incurs `+5.6%..+17.7%` single-token decode TPOT overhead due to native FP8 Tensor Core XQA vs. FP16 MMA + Ozaki registers. In addition, the compiled `_inv4_v2_cuda` extension is scoped strictly to full-rotary `128D` NeoX models; partial-interleaved RoPE (`GLM-4-9B`) and `D != 128` models (`Falcon3-7B`, `SmolLM2-1.7B`) use the PyTorch reference hook (`apply_inv4_reference_hook`).
5. **Same-Checkpoint Batch-Reduction Noise Floor and Zero-Overlap Lexical Memory Collapse.** Directly echoing *FantasticML*'s baseline measurement noise floor $f$ (`§4 Eq. 1` of [11]), changing only evaluation micro-batch size (`128` vs. `2,048`) on the identical quantized `Qwen4-35B-A3B` checkpoint shifts measured KL divergence by **`0.1123` nats** (`93.75%` top-1 token agreement / `6.25%` flips) purely from floating-point reduction order. Similarly, external zero-VRAM note retrieval that reaches `95.83%` (`NoteBank` hybrid; `91.67%` lexical-only) on `N = 24` keyword-overlapping RULER items drops to **`0.0%` (`0/240`)** for BM25-only (and `-18.33 pp` vs. BF16 for a 32M static CPU embedder hybrid on `Qwen3.5-9B`) under zero-lexical-overlap paraphrases.

---

## 7. Conclusion

Effective low-precision KV-cache serving requires matching the quantization transform to the model's rotary projection geometry and testing every component against uncrippled baselines across target sequence lengths and concurrency regimes. Removing stationary pre-RoPE key offsets via orthogonal register query folding and Dual-Row Ozaki / Knuth `TwoSum` splitting restores BF16-equivalent accuracy across `24,768` live `4K–16K` `vLLM` runs at **`0.000 bpd` per-token metadata**, more than doubles HBM-bound multi-tenant workflow goodput (`+116.1%` at `2×` and `+147.7%` at `4×` oversubscription), and routes 15 unseen models across 13 families at `93.33%` accuracy (`0` false negatives) under a frozen `15.0 dB` peak-SQNR threshold. When resident capacity beyond `1.4M` tokens on `32B` models is required, fused `2.69-bit` $E_8$ lattice PagedAttention delivers `6.12×` BF16 capacity and `1.66×` higher capacity-bound multi-tenant decode throughput than `vLLM 0.34.0`'s built-in `turboquant_3bit_nc`, while exact FP64 evaluations on `Qwen4-35B-A3B` demonstrate that per-head `k_norm` hybrid attention layers already achieve $< 5 \times 10^{-4}$ nats KL under simulated block-16 `NVFP4` without centering.

---

## Availability

The three zero-spill multi-architecture paged CUDA extensions (`chelated_kv/csrc/inv4_v2_cuda.cu`, `e8_paged_attention.cu`, `d4_q16_smem_lut.cu`), `vLLM 0.34.0` V1 attention backends (`chelated_kv/vllm_plugin/`), frozen `15.0 dB` SQNR router (`chelated_kv/router.py`), PyTorch partial/variable-dimension reference hook (`apply_inv4_reference_hook` in `chelated_kv/inv4_ops.py`), standalone numerical verifier (`chelated_kv/verify_inv4_and_router.py`), BibTeX metadata, and structured quantitative result tables are released under the Apache-2.0 License in `releases/2026-12-07_chelated-kv-vllm/` of the USAXSI Public Research repository: https://github.com/mattmre/USAXSI-Public-Research.

---

## Ethics

All experiments in this study used publicly released open-weight language models (`Qwen1.5`, `Qwen2.5`, `Qwen3`, `Qwen3-MoE`, `Qwen4`, `Llama-3.1`, `Llama-3.2`, `Mistral`, `GLM-4`, `Yi-1.5`, `Falcon3`, `Granite-3.2`, `Phi-4`, `OLMo-2`, `SmolLM2`, `Gemma-2`, and `DeepSeek-R1-Distill`) and public or synthetic benchmark datasets (`PG19`, `WikiText-103`, `RULER`, `EvalPlus HumanEval+`, `SWE-bench`, and synthetic multi-tenant retrieval/tool workloads). No private user data, customer traffic, or personally identifiable information was processed. Documenting negative controls—including short-context KL-clipping failure, isotropic over-centering degradation, and short-prompt disk-paging regression—helps prevent silent quality or latency regressions in deployed inference services.

---

## References

1. Ashkboos, S., Mohtashami, A., Croci, M. L., Li, B., Cameron, P., Jaggi, M., Alistarh, D., Hoefler, T., & Hensman, J. (2024). QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs. *Advances in Neural Information Processing Systems (NeurIPS 2024)*, arXiv:2404.00456.
2. Conway, J. H., & Sloane, N. J. A. (1982). Fast Quantizing and Decoding Algorithms for Lattice Quantizers and Codes. *IEEE Transactions on Information Theory*, 28(2), 227–232.
3. Hooper, C., Kim, S., Mohammadzadeh, H., Mahoney, M. W., Shao, Y. S., Keutzer, K., & Gholami, A. (2024). KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization. *Advances in Neural Information Processing Systems (NeurIPS 2024)*, arXiv:2401.18079.
4. Hsieh, C.-P., Sun, S., Kriman, S., Acharya, S., Rekesh, D., Jia, F., Zhang, Y., & Ginsburg, B. (2024). RULER: What's the Real Context Size of Your Long-Context Language Models? *Conference on Language Modeling (COLM 2024)*, arXiv:2404.06654.
5. Knuth, D. E. (1997). *The Art of Computer Programming, Volume 2: Seminumerical Algorithms* (3rd ed.). Addison-Wesley.
6. Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. *Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP 2023)*, pp. 611–626.
7. Liu, J., Xia, C. S., Wang, Y., & Zhang, L. (2023). Is Your Code Generated by ChatGPT Really Correct? Rigorous Evaluation of Large Language Models for Code Generation (EvalPlus). *Advances in Neural Information Processing Systems (NeurIPS 2023)*, arXiv:2305.01210.
8. Liu, Y., Li, H., Cheng, Y., Ray, S., Huang, Y., Zhang, Q., Du, K., Yao, J., Lu, S., Ananthanarayanan, G., Maire, M., Hoffmann, H., Holtzman, A., & Jiang, J. (2024). CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving. *Proceedings of ACM SIGCOMM 2024*, arXiv:2310.07240.
9. Liu, Z., Yuan, J., Jin, H., Zhong, S., Xu, Z., Braverman, V., Chen, B., & Hu, X. (2024). KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*, arXiv:2402.02750.
10. Liu, Z., Zhao, C., Fedorov, I., Soran, B., Choudhary, D., Krishnamoorthi, R., Chandra, V., Tian, Y., & Blankevoort, T. (2025). SpinQuant: LLM Quantization with Learned Rotations. *International Conference on Learning Representations (ICLR 2025)*, arXiv:2405.16406.
11. Lyu, B., Fu, H., Li, Z., et al. (2026). Fantastic ML Discoveries and Where to Find Them: Expert-Verified Evaluation of Agents at the Frontier of ML Research. *arXiv preprint arXiv:2612.03329*.
12. Ozaki, K., Ogita, T., Oishi, S., & Rump, S. M. (2012). Error-Free Transformations of Matrix Multiplication by Using Fast Routines of Matrix Multiplication and Its Applications. *Numerical Algorithms*, 59(1), 95–118.
13. Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024). RoFormer: Enhanced Transformer with Rotary Position Embedding. *Neurocomputing*, 568, 127063.
14. Yang, L., Dao, T., Netravali, R., Saha, R., & Balın, M. F. (2026). SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference. *arXiv preprint arXiv:2612.02036*.
15. Ye, Z., Chen, L., Lai, R., Lin, W., Zhang, Y., Wang, S., Chen, T., Kasikci, B., Grover, V., Krishnamurthy, A., & Ceze, L. (2025). FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving. *Proceedings of Machine Learning and Systems (MLSys 2025)*, arXiv:2501.01005.
