"""USAXSI Chelated-KV: Zero-Metadata Pre-RoPE Key-Phase Correction & 2.69-Bit E8 PagedAttention."""
from __future__ import annotations

__version__ = "1.0.0"

from . import inv4_ops, router, vllm_plugin
from .inv4_ops import (
    apply_inv4_reference_hook,
    calibrate_mu_pre_disjoint,
    inv4_v2_dequant_paged_kv_fp8,
    inv4_v2_dispatch_info,
    inv4_v2_fp8_paged_decode,
    inv4_v2_fp8_paged_logits_verify,
    inv4_v2_post_rope_center_fp8_cache,
    load_inv4_calibration,
    load_inv4_v2_cuda_ext,
    save_inv4_calibration,
)
from .router import (
    FROZEN_PEAK_SQNR_THRESHOLD_DB,
    FrozenRoutingDecision,
    compute_fp8_sqnr_gain_db,
    route_model_frozen_15db,
)
from .vllm_plugin.paged_ops import (
    d4_q16_smem_lut_verify,
    get_hadamard,
    load_d4_q16_smem_lut_cuda_ext,
    load_e8_paged_cuda_ext,
    make_ortho_matrix,
)

__all__ = [
    "__version__",
    "inv4_ops",
    "router",
    "vllm_plugin",
    "FROZEN_PEAK_SQNR_THRESHOLD_DB",
    "FrozenRoutingDecision",
    "compute_fp8_sqnr_gain_db",
    "route_model_frozen_15db",
    "apply_inv4_reference_hook",
    "calibrate_mu_pre_disjoint",
    "save_inv4_calibration",
    "load_inv4_calibration",
    "load_inv4_v2_cuda_ext",
    "load_e8_paged_cuda_ext",
    "load_d4_q16_smem_lut_cuda_ext",
    "inv4_v2_post_rope_center_fp8_cache",
    "inv4_v2_dequant_paged_kv_fp8",
    "inv4_v2_fp8_paged_decode",
    "inv4_v2_fp8_paged_logits_verify",
    "inv4_v2_dispatch_info",
    "d4_q16_smem_lut_verify",
    "get_hadamard",
    "make_ortho_matrix",
]
