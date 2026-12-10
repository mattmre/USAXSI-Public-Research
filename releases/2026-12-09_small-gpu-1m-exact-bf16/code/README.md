# 1M Exact-BF16 Context on a Single 24 GB GPU (`inkling-1m-exact-bf16`)

The standalone, `38`-file `Apache-2.0` Python / CUDA / Triton implementation and `191`-test verification suite for this release is maintained in its dedicated repository:

- **Code Repository (`Apache-2.0`):** https://github.com/mattmre/inkling-1m-exact-bf16
- **Paper Web Edition:** https://usaxsi.com/research/papers/inkling-1m-exact-bf16-rtx3090/
- **Interactive 3D & Measured-Data Lab:** https://usaxsi.com/research/labs/inkling-1m-exact-bf16-rtx3090/
- **Machine-Readable RTX 3090 Benchmark Ledger:** [`../results/rtx3090_verified_summary.json`](../results/rtx3090_verified_summary.json)

## Core Modules in `mattmre/inkling-1m-exact-bf16`

| Module | Function |
| :--- | :--- |
| `src/inkling_fixed_scale_loader.cuh` & `src/inkling_humming_fused_worker.py` | Fixed-width `6-bit` (`NVFP4`) and `4-bit` (`MXFP8`) lossless in-register expert-scale expansion (`364.5 MiB` saved, bit-identical BF16 GEMMs) |
| `src/inkling_phase1_worker.py` | Host-pinned `(201024, 2304)` token embedding (`1,339.7 MiB` device memory released) + `FULL_DECODE_ONLY` dense `128K` worker (`197.55 tok/s`) |
| `src/apply_vllm035_inkling_patches.py` | Reversible `vLLM 0.35.0` hunks splitting `40` in-graph local sliding-window visits from `8` eager-break global visits + `256-byte` FP32 RoPE Sliding DSpark |
| `src/inkling_page_index.py` | GPU `FPS-L2` centroid index (`R = 4` / `R = 2` all-8-head) + outward-rounded FP16 Haar certificates ($K_{\min} \le K_{\text{exact}} \le K_{\max}$) + RCPS escalation |
| `src/inkling_exact_bf16_pager.py` | Three-tier exact-BF16 pager: `2.0 GiB` Tier-0 VRAM slab, inclusive Tier-1 pinned RAM (`0.87 ms` `32`-page DMA), and write-once `2 MiB` `O_DIRECT` Tier-2 NVMe |
| `src/inkling_triton_paged_attn.py` | `SM_86` split-K Triton paged attention (`0.188 ms` `T = 8` verify) and single-specialization `O(n_cand)` page-union deduplication (`0.105 ms` at `2M`) |
| `scripts/launch_inkling_1m.sh` & `scripts/run_coding_long_bench.py` | `AUTO_GEAR=1` server launcher (`<= 128K` dense Phase 1; `> 128K` 3-tier sparse) and hidden `unittest` / 4-hop ADR real-workload graders |
