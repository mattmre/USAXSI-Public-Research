# `chelated_kv` — Paged CUDA Kernels, Frozen 15.0 dB Router & vLLM V1 Plugin

Reference implementation accompanying **Phase Before Precision: Zero-Metadata Pre-RoPE Key-Phase Correction, Frozen SQNR Routing, and 2.69-Bit E8 Lattice PagedAttention for vLLM** (`2026-12-07`).

## Shipped Modules

- `csrc/inv4_v2_cuda.cu` (`_inv4_v2_cuda`) — Zero-spill (`sm_80..sm_120`) `128D` NeoX pre-RoPE key-phase subtraction and Dual-Row Ozaki + 48-bit Knuth `TwoSum` register query-folding kernel (including the 4-instruction branchless `SM_80` `FP8 E4M3FN -> FP16x2` converter).
- `csrc/e8_paged_attention.cu` (`_e8_paged_cuda`) — Zero-spill fused `2.69-bit` asymmetric $E_8$ and `3.125-bit` lattice PagedAttention kernel.
- `csrc/d4_q16_smem_lut.cu` (`_d4_q16_smem_lut_cuda`) — Zero-spill $D_4$ shared-memory lookup-table PagedAttention kernel.
- `router.py` — Evaluated frozen `15.0 dB` peak-layer FP8 SQNR classifier (`route_model_frozen_15db`), routing `128D` NeoX models to compiled `_inv4_v2_cuda`, partial/non-128D models to `apply_inv4_reference_hook`, and `< 15.0 dB` models to native `FLASHINFER`.
- `inv4_ops.py` — Disjoint $\mu_{\text{pre}}$ calibration, CUDA dispatch wrappers, and `apply_inv4_reference_hook` (supporting partial-interleaved RoPE such as `GLM-4-9B` `rot=64/128` and variable head dimensions `D in {64, 128, 256}`).
- `vllm_plugin/` — `vLLM 0.34.0` V1 attention backends (`INV4_FP8_V2` and `CHELATED_E8_PAGED`).
- `verify_inv4_and_router.py` — Standalone mathematical and package-import verification script.

## Build & Verify

```bash
# Verify package imports, frozen 15.0 dB router, and orthogonal RoPE phase folding on CPU:
PYTHONPATH=.. python verify_inv4_and_router.py

# Build the three zero-spill paged CUDA extensions from source (requires CUDA toolkit + PyTorch):
TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;10.0;12.0+PTX" pip install --no-build-isolation -e.
```
