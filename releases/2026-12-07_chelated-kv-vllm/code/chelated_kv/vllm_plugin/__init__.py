"""vLLM 0.34.0 V1 PagedAttention Plugin for INV4_FP8_V2 and CHELATED_E8_PAGED Backends."""
from __future__ import annotations

from .backend import (
    ChelatedE8AttentionBackend,
    ChelatedE8AttentionImpl,
    ChelatedE8AttentionMetadata,
    ChelatedE8AttentionMetadataBuilder,
    E8PagedKVCache,
    clear_static_pre_rope_mu_registry,
    register_e8_vllm_plugin,
    register_static_pre_rope_mu_k,
)
from .inv4_backend import (
    Inv4Fp8V2AttentionBackend,
    Inv4Fp8V2AttentionImpl,
    clear_inv4_runtime_caches,
    register_inv4_vllm_plugin,
)
from .paged_ops import (
    ChelatedE8PageSpec,
    E8CodecMode,
    KVMemoryBudget,
    apply_rope_neox_mu,
    compute_kv_memory_budget,
    d4_q16_smem_lut_verify,
    decode_d4_q4_ref,
    decode_e8_q4_ref,
    e8_paged_attention,
    e8_paged_attention_flat_slab,
    e8_paged_attention_ref,
    encode_d4_q4_q2_ref,
    encode_d4_q4_ref,
    encode_e8_q4_q2_ref,
    encode_e8_q4_ref,
    get_d4_tables_v5,
    get_e8_q2_table,
    get_e8_tables,
    get_e8_tables_v5,
    get_hadamard,
    load_d4_q16_smem_lut_cuda_ext,
    load_e8_paged_cuda_ext,
    make_ortho_matrix,
    make_rope_inv_freq,
    reshape_and_cache_e8,
    reshape_and_cache_e8_flat_slab,
    reshape_and_cache_e8_ref,
)


def register_vllm_plugin(strict: bool = False) -> dict[str, bool]:
    """Register INV4_FP8_V2, INV4_FP8_PAGED, and CHELATED_E8_PAGED backends with vLLM V1.

    Passes `strict` through to both backend registrars and reports actual vLLM V1 registration state.
    """
    inv4_info = register_inv4_vllm_plugin(strict=strict)
    e8_info = register_e8_vllm_plugin(strict=strict)
    return {
        "inv4_fp8_v2_registered": bool(inv4_info.get("vllm_v1_registered", False)),
        "chelated_e8_paged_registered": bool(e8_info.get("vllm_v1_registered", False)),
    }


__all__ = [
    "ChelatedE8AttentionBackend",
    "ChelatedE8AttentionImpl",
    "ChelatedE8AttentionMetadata",
    "ChelatedE8AttentionMetadataBuilder",
    "E8PagedKVCache",
    "Inv4Fp8V2AttentionBackend",
    "Inv4Fp8V2AttentionImpl",
    "ChelatedE8PageSpec",
    "E8CodecMode",
    "KVMemoryBudget",
    "apply_rope_neox_mu",
    "clear_inv4_runtime_caches",
    "clear_static_pre_rope_mu_registry",
    "compute_kv_memory_budget",
    "d4_q16_smem_lut_verify",
    "decode_d4_q4_ref",
    "decode_e8_q4_ref",
    "e8_paged_attention",
    "e8_paged_attention_flat_slab",
    "e8_paged_attention_ref",
    "encode_d4_q4_q2_ref",
    "encode_d4_q4_ref",
    "encode_e8_q4_q2_ref",
    "encode_e8_q4_ref",
    "get_d4_tables_v5",
    "get_e8_q2_table",
    "get_e8_tables",
    "get_e8_tables_v5",
    "get_hadamard",
    "load_d4_q16_smem_lut_cuda_ext",
    "load_e8_paged_cuda_ext",
    "make_ortho_matrix",
    "make_rope_inv_freq",
    "register_e8_vllm_plugin",
    "register_inv4_vllm_plugin",
    "register_static_pre_rope_mu_k",
    "register_vllm_plugin",
    "reshape_and_cache_e8",
    "reshape_and_cache_e8_flat_slab",
    "reshape_and_cache_e8_ref",
]
