# Release Results Ledger — `2026-12-09_small-gpu-1m-exact-bf16`

- **Study Completed & Published:** `2026-12-09`
- **Hardware:** `1× NVIDIA GeForce RTX 3090` (`24,576 MiB`, `SM_86`, `PCIe 4.0 x16`, `63.9 GiB` host RAM, `31.0 GiB` WSL2 process cap)
- **Model & Stack:** `Inkling-2-Mini-Derisked` (`max_position_embeddings = 1,048,576`, `0%` weight requantization, `100%` exact `bfloat16` KV default) on `vLLM 0.35.0`, `PyTorch 2.14.0+cu130`, `humming-kernels 0.1.20`, `Triton 3.8.0`
- **Code Repository (`Apache-2.0`):** https://github.com/mattmre/inkling-1m-exact-bf16
- **Machine-Readable Receipts:** [`rtx3090_verified_summary.json`](rtx3090_verified_summary.json)

## 1. Apples-to-Apples `1× RTX 3090` Context Ladder (`0` OOMs)

| Context | Prompt Tokens | Stock `vLLM 0.35.0` | Exact-BF16 (`AUTO_GEAR=1`) | Exact Keys | Prefill (`tok/s`) | Decode Avg / Peak (`tok/s`) | VRAM Hit | NVMe Write / Read |
| :--- | ---: | :--- | :--- | :---: | ---: | ---: | ---: | :--- |
| `Short T3` | `~40` | `98.02 tok/s` (`64K` win) | `8`-break `PIECEWISE` + `DSpark` | — | `0.12 s` TTFT | `86.05` | `100%` | `0 / 0` |
| `4K` | `3,360` | Serves in `64K` win | Exact global Triton slab | `6/6` | `2,776` | `164.71` | `100%` | `0 / 0` |
| `64K` | `64,416` | Serves (`103.74` @ `69K`) | Sparse `topk=64`, Tier 0 | `6/6` | `1,629` | `108.11` | `100%` | `0 / 0` |
| `128K` | `127,479` | **OOM (Crash)** | Dense Phase 1 + `FULL_DECODE_ONLY` | `6/6` | `1,078` | **`197.55`** | `100%` | `0 / 0` |
| `256K` | `257,850` | **OOM (Crash)** | Sparse `topk=64`, Tier 0 + incl. Tier 1 | `6/6` | `1,537` | **`51.42 / 63.4`** | `36.2%` | `0 / 0` |
| `512K` | `523,118` | **OOM (Crash)** | Sparse `topk=64`, 8-head `R=2`, `nb=16` | `6/6` | `1,045–1,489` | `30.86 / 39.8` | `16.4%` | `1.11 / 0.19 GiB` |
| `1M` (`LOCK_1M`) | `1,035,134` | **OOM (Crash)** | Sparse `topk=64`, `nb=16`, Tiers 0+1+2 | **`6/6`** | `1,400` | `14.67 / 23.6` | `5.0%` | `35.55 / 18.01 GiB` |
| `2M` (Stretch) | `2,092,163` | **OOM (Crash)** | Sparse `topk=64`, `nb=16`, Tiers 0+1+2 | **`5/6`** (`83.3%`) | `1,111` | `8.32 / 13.3` | `1.3%` | `63.09 / 90.39 GiB` |
| `2×32K` Concurrent | `64,026 × 2` | **OOM (`1M` server)** | Shared pool (`max_num_seqs=2`) | **`24/24`** | `1,073` | `52.8` sum / `80.7` pk | `88.6%` | `0 / 0` |

## 2. Real-World Workloads (`temperature=0.0`, `0.0 MiB` NVMe) & Opt-In `int8_g32`

- **`64K` (`64,325` tok) Multi-File Python Bug-Fix (Exact BF16):** **PASS (`38/38` hidden `unittest` assertions)** across depths `15% / 50% / 85%` at **`92.46 tok/s`** (`4,052` output tokens).
- **`64K` (`64,462` tok) & `256K` (`261,591` tok) 4-Hop ADR Reconciliation (Exact BF16):** **PASS (`5/5` fields)** at **`73.61 tok/s`** (`64K`) and **`37.56 tok/s`** (`256K`).
- **`256K` (`260,755` tok) Multi-File Python Bug-Fix (Exact BF16, Negative Control):** Decoded at `66.57–81.26 tok/s` (`105.4 tok/s` engine window peak), `0.0 MiB` NVMe, but greedy `temperature=0.0` chain-of-thought repeated to `finish_reason=length` (**counted as not passed**).
- **Opt-In `int8_g32` (`139,264 B`/page = `1.882×`, `0.161 ms` Triton, `0.4035 ms` `32`-page DMA):** Passed `512K` (`523,118` tok) **`6/6` at `23.23 / 29.0 tok/s` with `0.0 MiB` NVMe** (eliminating `1.11 GiB` BF16 spill) and `256K` 4-hop ADR `5/5` (`24.9 tok/s`), but `< 0.004` perturbations on `NVFP4`-expert NoPE layers triggered self-doubt loops on `2/3` `256K` needle runs (`finish_reason=length`), keeping Exact `bfloat16` as the verified default.
