# Empirical Results Summary — Release `2026-12-07`

Tied to **[Phase Before Precision: Zero-Metadata Pre-RoPE Key-Phase Correction, Frozen SQNR Routing, and 2.69-Bit E8 Lattice PagedAttention for vLLM](../papers/phase-before-precision-chelated-kv-vllm/manuscript.md)** (`2026-12-07`). Machine-readable data: [`dec07_chelated_kv_results.json`](dec07_chelated_kv_results.json).

## 1. Powered `4K–16K` Equivalence (`A100-80GB`) & Separate `32K` Dynamic `FP8` Test (`L4-24GB`)

| Hardware / Model / KV Arm | Contexts (`N`) | KV Token Pool (`vs. BF16`) | Fractional Mean | Strict EM | Fractional `Δ` (`95% CI`) | Strict McNemar `p` | Gate |
| :--- | :---: | --: | --: | --: | :---: | --: | :---: |
| `A100` · `Qwen2.5-7B` / `bf16_kv` | `4K–16K` (`5,184`) | `1,011,712` (`1.00×`) | `79.04%` | `71.37%` | *(ref)* | — | ref |
| **`A100` · `Qwen2.5-7B` / `inv4_fp8_v2`** | `4K–16K` (`5,184`) | **`2,035,712` (`2.01×`)** | **`79.02%`** | **`70.64%`** | **`-0.02 pp`** `[-1.10, +1.06]` | `0.2382` | **PASS** |
| `A100` · `Qwen2.5-7B` / `kl_clipped_stock_fp8` | `4K–16K` (`5,184`) | `1,986,560` (`1.96×`) | `75.44%` | `64.47%` | **`-3.61 pp`** `[-4.91, -2.31]` | **`7.93e-20`** | **FAIL** |
| **`A100` · `Llama-3.1-8B` / `inv4_fp8_v2`** | `4K–16K` (`4,608`) | **`883,712` (`2.01×`)** | **`70.48%`** | **`67.47%`** | **`-0.65 pp`** `[-1.65, +0.36]` | `0.1011` | **PASS** |
| `L4` · `Qwen2.5-7B` / `bf16_kv` | `32K` (`48`) | `70,656` (`1.00×`) | `78.96%` | — | *(ref)* | — | ref |
| **`L4` · `Qwen2.5-7B` / `inv4_fp8_v2`** | `32K` (`48`) | **`139,264` (`1.97×`)** | **`77.08%`** | — | `-1.88 pp` | `1.0000` | **PASS** |
| `L4` · `Qwen2.5-7B` / `fp8_per_token_head` | `32K` (`48`) | `137,024` (`1.94×`) | `0.00%` | `0.00%` | **`-78.96 pp`** (`2.76×` slower TTFT) | **`4.66e-10`** | **FAIL** |

## 2. Frozen `15.0 dB` SQNR Census (`15` Unseen Models Across `13` Families, `4,320` Live Runs)

- **Router Performance:** `14/15` (`93.33%` accuracy), `0` false negatives (`100.0%` sensitivity), `11/12` (`91.67%` specificity); `12` models on compiled `128D` NeoX CUDA, `3` non-128D/partial-RoPE models (`GLM-4-9B`, `Falcon3-7B`, `SmolLM2-1.7B`) on `apply_inv4_reference_hook`.
- **True Positives:** `Qwen2.5-1.5B` (`+37.10 dB`, `16.67% -> 71.77%`), `Qwen2.5-Math-7B` (`+33.92 dB`, `13.75% -> 65.52%`), and `zai-org/GLM-4-9B-0414` (`+18.24 dB`, moderate stock-FP8 drop `78.02% -> 71.88%`, `-6.15 pp`, $p = 0.125$; recovered to `79.48%`, `+7.60 pp`, $p = 0.03125$).
- **Isotropic Over-Centering Negative Control:** Forcing centering onto bypassed `Hermes-3-Llama-3.1-8B` (`+9.39 dB`) reduces 16K RULER by `-8.23 pp` (`68.44%` vs. `76.67%` BF16).

## 3. `c = 16` HBM-Bound Multi-Tenant `2×2` Factorial (`A100-40GB`, `576` Sessions)

- **In-VRAM `INV4_FP8_V2` Lift:** `+25.12%` at `1×` fit (`LCB95 +12.91%`), **`+116.12%` (`2.16×`)** at `2×` oversubscription (`LCB95 +58.48%`), and **`+147.73%` (`2.48×`)** at `4×` oversubscription (`LCB95 +57.64%`).
- **Short-Prompt Disk Paging Negative Control (`3.8K` Tokens):** Marginal disk-paging effect is **`-38.99%`** (`95% CI [-65.23%, -11.62%]`) at `2×` and `-38.98%` point estimate (`95% CI [-78.57%, +69.02%]`) at `4×`.

## 4. `2.69-Bit` $E_8$ PagedAttention vs. Stock `vLLM 0.34.0` `turboquant_3bit_nc` (`RTX PRO 6000 Blackwell`)

- **Physical KV Pool (`65.7 GiB` Slab, Default `8K` Chunking):** `1,470,272` tokens (`6.12×` BF16, `2.82×` FP8, `1.39×` `turboquant_3bit_nc`).
- **32K RULER (`N = 60`, Single-Pass `32K` Prefill, `5.54×` Pool):** `94.00%` vs. `94.33%` BF16 (`-0.33 pp`).
- **`590K–786K` Multi-Tenant Decode:** **`87.52 / 87.54 tok/s`** (`1.66×` stock `turboquant_3bit_nc` `52.79 / 52.83 tok/s`; `5.92×–6.75×` thrashing FP8 `14.78 / 12.96 tok/s`).

## 5. `Qwen4-35B-A3B` Real-Weight FP64 `HEAD_DIM = 256` Audit

- Across all 10 streamed QSA layers (`rot = 64 / pass = 192`, post-`k_norm`), `max|μ_pre| = 4.302` and simulated uncentered block-16 `NVFP4` (`nvfp4_sim`) achieves **`0.0004951` nats attention KL** (`0.9992` output cosine; `+0.65 dB` / `+0.63 dB` centering delta), showing pre-RoPE centering is unnecessary on `Qwen4-35B-A3B`.
