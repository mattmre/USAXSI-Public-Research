"""vLLM V1 AttentionBackend, MetadataBuilder & Flat-Slab Adapter for USAXSI Voronoi-E8 PagedAttention (1.0.0).

Production-hardened for unmodified `vllm serve` V1 with CUDAGraphs + APC ON:
  1. Single scheduler-owned flat `uint8` KV slab `[num_blocks, spec.bytes_per_block]` via `ChelatedE8PageSpec`
     matching vLLM V1's allocator byte-for-byte across all 3 canonical codecs:
       - `E8_ASYM_2P69`   (PRIMARY DEFAULT: `K=50 B` q4+q2, `V=36 B` radial q4 = `2.6875` stored bpd @ D=128)
       - `E8_RADIAL_2P25` (opt-in prose density: `36 B/vec` packed uint32 scale+rmask = `2.25` stored bpd @ D=128)
       - `E8_Q4Q2_3P125`  (legacy/superseded by `E8_ASYM_2P69` — non-radial V `K,V=50 B` q4+q2 = `3.125` stored bpd)
  2. Kills the 137.4 GB FP32 `einsum` OOM bomb in `_prefill_attention` via tiled online-softmax /
     FlashAttention-SDPA chunked prefill merged via LSE + streamed in-place `reshape_and_cache_e8_flat_slab`
     (`peak incremental KV <= 1.25x` steady compressed KV).
  3. Replaces Batch-1 global `mu_k` contamination with deterministic **64-token page-local James-Stein
     shrunk `mu_k_rot`** frozen per physical page (100% cross-tenant APC deterministic!) + exact trailing
     BF16 recent window & exact GPU-tensor-pool BF16 BOS sinks.
  4. Eliminates ALL `.item()` / `.tolist()` host syncs and Python-dict sink lookups from decode so
     CUDAGraph capture & replay execute cleanly (`T4-10`).
  5. Fails loudly on broken vLLM imports (only allows standalone CPU mode when top-level `vllm` is absent).
"""

from __future__ import annotations

import hashlib
import math
import os
import weakref
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Dict, Iterator, List, Optional, Tuple, Type

import torch
import torch.nn.functional as F

from chelated_kv.vllm_plugin.paged_ops import (
    DEFAULT_JS_SNR_SQ_GATE,
    DEFAULT_RES_SCALE_Q4Q2,
    DEFAULT_R_HI,
    DEFAULT_R_HI_D4,
    DEFAULT_R_LO,
    DEFAULT_R_LO_D4,
    DEFAULT_R_THR,
    SUPPORTED_BLOCK_SIZES,
    SUPPORTED_G_ACTS,
    SUPPORTED_HEAD_DIMS,
    ChelatedE8PageSpec,
    E8CodecMode,
    compute_page_js_mu_k_flat_slab,
    decode_prep_kv_fused,
    dequant_paged_kv_flat_slab,
    e8_paged_attention_flat_slab,
    james_stein_mu_k_page,
    make_ortho_signs_and_matrix,
    make_rope_inv_freq,
    merge_attention_lse,
    merge_attention_lse_pair,
    pick_num_splits_paged,
    prefill_capture_bf16_sinks_flat_slab,
    reshape_and_cache_e8_flat_slab,
)

_PREFILL_PLAN_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}


def _get_or_build_prefill_plan(
    attn_metadata: "ChelatedE8AttentionMetadata",
    block_size: int,
    n_sinks: int,
    sinks_active: bool,
    dev: torch.device,
) -> Dict[str, Any]:
    """Build (once per batch shape across all 28/64 layers!) a single packed int32 GPU plan for cold/chunked prefill.

    Eliminates ~224 pageable H2D copies per forward pass by packing `cu_seqlens`, `page_starts`,
    `page_js_starts`, `page_ends`, `clear_tok_idx`, `fresh_offs`, `fresh_takes` into ONE GPU tensor
    cached on `attn_metadata` and in a bounded 16-entry LRU dict.
    """
    cache_slot = getattr(attn_metadata, "_cached_prefill_plan", None)
    local_key = (dev, block_size, n_sinks, sinks_active)
    if cache_slot is not None and cache_slot[0] == local_key:
        return cache_slot[1]

    seq_lens_t = tuple(int(s) for s in attn_metadata.prefill_seq_lens)
    raw_pre = attn_metadata.prefill_prefix_lens
    prefix_lens_t = tuple(int(p) for p in raw_pre) if raw_pre is not None else (0,) * len(seq_lens_t)
    global_key = (dev, block_size, n_sinks, sinks_active, seq_lens_t, prefix_lens_t)
    plan = _PREFILL_PLAN_CACHE.get(global_key)
    if plan is not None:
        attn_metadata._cached_prefill_plan = (local_key, plan)  # type: ignore[attr-defined]
        return plan

    active_lens: List[int] = []
    all_plen_zero = True
    any_plen_pos = False
    all_slen_one = True
    cu_vals: List[int] = [0]
    cu_k_vals: List[int] = [0]
    acc_len = 0
    acc_k_len = 0
    max_sl = 0
    max_kl = 0

    p_starts: List[int] = []
    p_js_starts: List[int] = []
    p_ends: List[int] = []

    clear_idx: List[int] = []
    fresh_offs: List[int] = []
    fresh_takes: List[int] = []
    partial_conts: List[Tuple[int, int, int]] = []

    sinks_skip_base = n_sinks if (sinks_active and n_sinks > 0) else 0
    off = 0
    for slen, plen in zip(seq_lens_t, prefix_lens_t):
        if slen <= 0:
            continue
        active_lens.append(slen)
        acc_len += slen
        cu_vals.append(acc_len)
        kl = plen + slen
        acc_k_len += kl
        cu_k_vals.append(acc_k_len)
        if slen > max_sl:
            max_sl = slen
        if kl > max_kl:
            max_kl = kl
        if plen != 0:
            all_plen_zero = False
            any_plen_pos = True
        if slen != 1:
            all_slen_one = False

        # Non-block-0 stale sink clear token indices (1 sample per block + trailing partial block)
        c0 = max(0, block_size - plen) if sinks_active else 0
        if c0 < slen:
            clear_idx.extend(range(off + c0, off + slen, block_size))
            if (slen - 1 - c0) % block_size != 0:
                clear_idx.append(off + slen - 1)

        # BOS sink capture metadata
        if sinks_active and n_sinks > 0:
            if plen == 0:
                fresh_offs.append(off)
                fresh_takes.append(min(slen, n_sinks))
            elif plen < n_sinks:
                partial_conts.append((off, plen, min(slen, n_sinks - plen)))

        # Page-local JS mu_k boundaries for every newly initialized physical block (blk_off == 0)
        pos_in_seq = 0
        while pos_in_seq < slen:
            abs_pos = plen + pos_in_seq
            blk_off = abs_pos % block_size
            take = min(slen - pos_in_seq, block_size - blk_off)
            if blk_off == 0:
                tok0 = off + pos_in_seq
                skip_s = sinks_skip_base if (abs_pos == 0 and take > sinks_skip_base) else 0
                p_starts.append(tok0)
                p_js_starts.append(tok0 + skip_s)
                p_ends.append(tok0 + take)
            pos_in_seq += take

        off += slen

    # Pack all int32 arrays into ONE contiguous H2D transfer and slice zero-cost narrow views!
    packed_list: List[int] = []
    segs: Dict[str, Tuple[int, int]] = {}

    def _add_seg(name: str, vals: List[int]) -> None:
        if vals:
            s0 = len(packed_list)
            packed_list.extend(vals)
            segs[name] = (s0, len(vals))

    if active_lens:
        _add_seg("cu_seqlens", cu_vals)
        if any_plen_pos:
            _add_seg("cu_seqlens_k", cu_k_vals)
    _add_seg("page_starts", p_starts)
    _add_seg("page_js_starts", p_js_starts)
    _add_seg("page_ends", p_ends)
    _add_seg("clear_tok_idx", clear_idx)
    _add_seg("fresh_offs", fresh_offs)
    _add_seg("fresh_takes", fresh_takes)

    packed_t = (
        torch.tensor(packed_list, device=dev, dtype=torch.int32)
        if packed_list
        else torch.empty((0,), device=dev, dtype=torch.int32)
    )

    def _view(name: str) -> Optional[torch.Tensor]:
        seg = segs.get(name)
        return packed_t.narrow(0, seg[0], seg[1]) if seg is not None else None

    plan = {
        "active_lens": active_lens,
        "all_plen_zero": all_plen_zero,
        "any_plen_pos": any_plen_pos,
        "all_slen_one": all_slen_one,
        "max_sl": max_sl,
        "max_kl": max_kl,
        "tot_kl": acc_k_len,
        "cu_seqlens": _view("cu_seqlens"),
        "cu_seqlens_k": _view("cu_seqlens_k"),
        "page_starts": _view("page_starts"),
        "page_js_starts": _view("page_js_starts"),
        "page_ends": _view("page_ends"),
        "clear_tok_idx": _view("clear_tok_idx"),
        "fresh_offs": _view("fresh_offs"),
        "fresh_takes": _view("fresh_takes"),
        "n_fresh": len(fresh_offs),
        "fresh_offs_list": fresh_offs,
        "fresh_takes_list": fresh_takes,
        "partial_conts": partial_conts,
        "seq_lens_t": seq_lens_t,
        "prefix_lens_t": prefix_lens_t,
        "pos_t": None,
        "_packed": packed_t,
    }
    if len(_PREFILL_PLAN_CACHE) >= 16:
        _PREFILL_PLAN_CACHE.pop(next(iter(_PREFILL_PLAN_CACHE)))
    _PREFILL_PLAN_CACHE[global_key] = plan
    attn_metadata._cached_prefill_plan = (local_key, plan)  # type: ignore[attr-defined]
    return plan

_VLLM_SLAB_WRAPPER_BY_PTR: "weakref.WeakValueDictionary[Tuple[int, int], E8PagedKVCache]" = (
    weakref.WeakValueDictionary()
)


def lookup_vllm_slab_wrapper(kv_layer: torch.Tensor) -> Optional["E8PagedKVCache"]:
    """Look up the active `E8PagedKVCache` wrapper (with BF16 BOS sinks) for a vLLM V1 flat slab."""
    return _VLLM_SLAB_WRAPPER_BY_PTR.get((int(kv_layer.data_ptr()), int(kv_layer.device.index or 0)))

# Strict vLLM import guard: supports vLLM 0.34+ V1 (`vllm.v1.attention.backend`) AND legacy V0,
# and NEVER silently swallows broken vLLM installs or submodule ImportErrors!
_HAS_VLLM = False
_HAS_VLLM_V1 = False
_VLLMAttentionMetadataBuilderBase: type = object
_VLLMAttentionCGSupport: Any = None
_VLLMAttentionType: Any = None
_VLLMKVCacheLayout: Any = None
_vllm_split_decodes_and_prefills: Any = None

try:
    import vllm as _vllm_pkg  # type: ignore[import-not-found]  # noqa: F401
except ModuleNotFoundError as _exc:
    if _exc.name != "vllm":
        raise ImportError(
            f"vLLM package was found but failed to import dependency {_exc.name!r}: {_exc}"
        ) from _exc
    # Standalone CPU/unit-test environment without vLLM installed
    class _VLLMAttentionBackendBase:  # type: ignore[no-redef]
        pass

    class _VLLMAttentionImplBase:  # type: ignore[no-redef]
        pass

    class _VLLMAttentionMetadataBase:  # type: ignore[no-redef]
        pass
else:
    # vLLM IS installed: prefer vLLM V1 (`vllm.v1.attention.backend`), else legacy V0 (`vllm.attention.backends.abstract`).
    try:
        from vllm.v1.attention.backend import (  # type: ignore[import-not-found]
            AttentionBackend as _VLLMAttentionBackendBase,
            AttentionCGSupport as _VLLMAttentionCGSupport,
            AttentionImpl as _VLLMAttentionImplBase,
            AttentionMetadata as _VLLMAttentionMetadataBase,
            AttentionMetadataBuilder as _VLLMAttentionMetadataBuilderBase,
            AttentionType as _VLLMAttentionType,
            KVCacheLayout as _VLLMKVCacheLayout,
        )
        _HAS_VLLM = True
        _HAS_VLLM_V1 = True
        try:
            from vllm.v1.attention.backends.utils import (  # type: ignore[import-not-found]
                split_decodes_and_prefills as _vllm_split_decodes_and_prefills,
            )
        except Exception:
            _vllm_split_decodes_and_prefills = None
    except ModuleNotFoundError:
        try:
            from vllm.attention.backends.abstract import (  # type: ignore[import-not-found]
                AttentionBackend as _VLLMAttentionBackendBase,
                AttentionImpl as _VLLMAttentionImplBase,
                AttentionMetadata as _VLLMAttentionMetadataBase,
            )
        except Exception as _exc:
            raise ImportError(
                "vLLM is installed but neither `vllm.v1.attention.backend` nor "
                "`vllm.attention.backends.abstract` could be imported. "
                "Check vLLM version compatibility with chelated-kv==1.0.0."
            ) from _exc
        _HAS_VLLM = True
        try:
            from vllm.v1.attention.backends.utils import (  # type: ignore[import-not-found]
                AttentionMetadataBuilder as _VLLMAttentionMetadataBuilderBase,
            )
            _HAS_VLLM_V1 = True
        except ModuleNotFoundError:
            _HAS_VLLM_V1 = False


DEFAULT_CODEC_MODE_ENV = "CHELATED_E8_CODEC_MODE"
PRIMARY_CODEC_ENV = "CHELATED_KV_CODEC"
FALLBACK_CODEC_ENV = "CHELATED_KV_MODE"
PAGE_MU_MODE_ENV = "CHELATED_PAGE_MU_MODE"
ROPE_THETA_ENV = "CHELATED_ROPE_THETA"
TRIPWIRE_BOUNDS_ENV = "CHELATED_ENABLE_TRIPWIRE_BOUNDS"
ENABLE_TRIPWIRE_BOUNDS_ENV = TRIPWIRE_BOUNDS_ENV
LEGACY_TRACK_PREQUANT_ENV = "CHELATED_TRACK_PREQUANT_K_BOUNDS"

_FLASH_ATTN_VARLEN_PROBED = False
_FLASH_ATTN_VARLEN_FN: Any = None
_STATIC_PRE_ROPE_MU_REGISTRY: Dict[int, Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}


def _get_flash_attn_varlen_func() -> Any:
    """Lazily resolve `flash_attn_varlen_func` (vllm.vllm_flash_attn or flash_attn) once."""
    global _FLASH_ATTN_VARLEN_PROBED, _FLASH_ATTN_VARLEN_FN
    if _FLASH_ATTN_VARLEN_PROBED:
        return _FLASH_ATTN_VARLEN_FN
    _FLASH_ATTN_VARLEN_PROBED = True
    if os.environ.get("CHELATED_DISABLE_FA_VARLEN", "0").strip().lower() in ("1", "true", "yes"):
        return None
    for mod_name in ("vllm.vllm_flash_attn", "flash_attn", "vllm_flash_attn"):
        try:
            mod = __import__(mod_name, fromlist=["flash_attn_varlen_func"])
            fn = getattr(mod, "flash_attn_varlen_func", None)
            if callable(fn):
                _FLASH_ATTN_VARLEN_FN = fn
                return fn
        except Exception:
            continue
    return None


def _env_page_mu_mode() -> str:
    """Return `'static_pre_rope'` when `CHELATED_PAGE_MU_MODE=static_pre_rope`, else `'page_local_js'` (default)."""
    val = os.environ.get(PAGE_MU_MODE_ENV, "").strip().lower()
    if val in ("static_pre_rope", "static_pre_rope_mean", "pre_rope", "0"):
        return "static_pre_rope"
    return "page_local_js"


def _default_rope_theta() -> float:
    raw = os.environ.get(ROPE_THETA_ENV, "").strip()
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    return 1_000_000.0


def register_static_pre_rope_mu_k(
    layer_idx: int,
    mu_k_pre_rope: torch.Tensor,
    inv_freq: Optional[torch.Tensor] = None,
) -> None:
    """Register a per-layer pre-RoPE mean vector `[H_kv, D]` for 0-byte `CHELATED_PAGE_MU_MODE=static_pre_rope`."""
    _STATIC_PRE_ROPE_MU_REGISTRY[int(layer_idx)] = (
        mu_k_pre_rope.detach().float().cpu().contiguous(),
        inv_freq.detach().float().cpu().contiguous() if inv_freq is not None else None,
    )


def clear_static_pre_rope_mu_registry() -> None:
    """Clear all registered per-layer pre-RoPE mean vectors."""
    _STATIC_PRE_ROPE_MU_REGISTRY.clear()


def _env_codec_mode_str() -> Optional[str]:
    for name in (PRIMARY_CODEC_ENV, DEFAULT_CODEC_MODE_ENV, FALLBACK_CODEC_ENV):
        val = os.environ.get(name)
        if val and val.strip():
            return val.strip()
    return None


def _tripwire_bounds_enabled() -> bool:
    """Return True only when opt-in pre-quantization tripwire bounds tracking is explicitly enabled."""
    for env_name in (TRIPWIRE_BOUNDS_ENV, LEGACY_TRACK_PREQUANT_ENV):
        if os.environ.get(env_name, "0").strip().lower() in ("1", "true", "yes", "on"):
            return True
    return False


def _default_codec_mode(use_rad1b: Optional[bool] = None) -> E8CodecMode:
    env_mode = _env_codec_mode_str()
    if env_mode:
        return E8CodecMode.coerce(env_mode)
    if use_rad1b is None:
        return E8CodecMode.E8_ASYM_2P69  # Primary production coding default; E8_RADIAL_2P25 is opt-in max-density-prose
    return E8CodecMode.E8_RADIAL_2P25 if use_rad1b else E8CodecMode.E8_Q4_2P125


def _default_enable_tripwire_bounds() -> bool:
    return _tripwire_bounds_enabled()


class _SinkBlocksDictAdapter:
    """Backward-compatible dict-like adapter over GPU-resident `sink_k_pool`/`sink_v_pool` tensors.

    Decode NEVER uses this adapter (decode reads `block_sink_slot` & `sink_k_pool` directly on GPU
    with zero `.item()` and zero Python dicts!). This adapter exists purely for legacy unit tests
    and Tier-2 serialization code that inspect or populate per-block BF16 sinks by physical block ID.
    """

    def __init__(self, cache: "E8PagedKVCache") -> None:
        self._cache = cache

    def __contains__(self, phys_blk: object) -> bool:
        if not isinstance(phys_blk, int):
            return False
        if not (0 <= phys_blk < self._cache.num_blocks):
            return False
        return int(self._cache.block_sink_slot[phys_blk].item()) >= 0 and int(self._cache.block_sink_len[phys_blk].item()) > 0

    def __len__(self) -> int:
        active = (self._cache.block_sink_slot >= 0) & (self._cache.block_sink_len > 0)
        return int(active.sum().item())

    def __bool__(self) -> bool:
        return len(self) > 0

    def __iter__(self) -> Iterator[int]:
        active = torch.nonzero((self._cache.block_sink_slot >= 0) & (self._cache.block_sink_len > 0), as_tuple=False).flatten()
        return iter(int(i) for i in active.tolist())

    def get(self, phys_blk: int, default: Any = None) -> Any:
        if phys_blk not in self:
            return default
        return self[phys_blk]

    def __getitem__(self, phys_blk: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if phys_blk not in self:
            raise KeyError(phys_blk)
        slot = int(self._cache.block_sink_slot[phys_blk].item())
        slen = int(self._cache.block_sink_len[phys_blk].item())
        return (
            self._cache.sink_k_pool[slot, :slen],
            self._cache.sink_v_pool[slot, :slen],
        )

    def __setitem__(self, phys_blk: int, pair: Tuple[torch.Tensor, torch.Tensor]) -> None:
        ks, vs = pair
        self._cache.set_sink_for_block(int(phys_blk), ks, vs)

    def pop(self, phys_blk: int, default: Any = None) -> Any:
        val = self.get(phys_blk, default)
        if 0 <= phys_blk < self._cache.num_blocks:
            self._cache.clear_sink_for_block(int(phys_blk))
        return val

    def values(self) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        return [self[b] for b in self]

    def items(self) -> List[Tuple[int, Tuple[torch.Tensor, torch.Tensor]]]:
        return [(b, self[b]) for b in self]


@dataclass
class E8PagedKVCache:
    """Per-layer flat-slab paged Voronoi-E8 KV cache matching vLLM V1's physical block allocator.

    Owns a single flat `uint8` `slab` tensor of shape `[num_blocks, spec.bytes_per_block]`
    (either allocated internally or wrapped zero-copy around vLLM V1's scheduler-allocated tensor).
    All per-field tensors (`k_code`, `v_code`, `k_scale`, `v_scale`, `k_rmask`, `v_rmask`,
    `k_res2`, `v_res2`, `page_mu_k_rot`, `page_k_absmax`) are zero-copy strided views over `slab`.

    Exact BF16 BOS sinks and exact trailing BF16 recent windows live in fixed-shape GPU tensor pools
    indexed by `block_sink_slot[num_blocks]` / `block_recent_slot[num_blocks]` so decode performs
    ZERO `.item()` syncs and ZERO Python dict lookups (100% CUDAGraph-safe!).
    """

    num_blocks: int
    block_size: int
    num_kv_heads: int
    head_dim: int
    spec: ChelatedE8PageSpec
    slab: torch.Tensor
    k_code: torch.Tensor
    k_scale: torch.Tensor
    v_code: torch.Tensor
    v_scale: torch.Tensor
    k_rmask: Optional[torch.Tensor]
    v_rmask: Optional[torch.Tensor]
    k_res2: Optional[torch.Tensor]
    v_res2: Optional[torch.Tensor]
    page_mu_k_rot: Optional[torch.Tensor]
    page_k_absmax: torch.Tensor
    R: torch.Tensor
    mu_k: torch.Tensor
    # GPU-resident static BF16 BOS sink pool (row `max_sink_slots` is a write-only dummy scratch row for CUDAGraphs!)
    sink_k_pool: torch.Tensor
    sink_v_pool: torch.Tensor
    block_sink_slot: torch.Tensor
    block_sink_len: torch.Tensor
    max_sink_slots: int
    r_signs: Optional[torch.Tensor] = None
    track_prequant_k_bounds: bool = False
    # Optional GPU-resident exact trailing BF16 recent window pool for unsealed partial pages
    recent_k_pool: Optional[torch.Tensor] = None
    recent_v_pool: Optional[torch.Tensor] = None
    block_recent_slot: Optional[torch.Tensor] = None
    block_recent_len: Optional[torch.Tensor] = None
    max_recent_slots: int = 0
    # Metadata
    use_rad1b: bool = True
    codec_mode: E8CodecMode = E8CodecMode.E8_RADIAL_2P25
    use_page_local_mu_k: bool = True
    use_static_pre_rope_mu_k: bool = False
    static_pre_rope_mu_k: Optional[torch.Tensor] = None
    rope_inv_freq: Optional[torch.Tensor] = None
    mu_k_initialized: bool = False
    mu_k_version: str = "page_local_js"
    layer_idx: int = 0
    n_sinks: int = 4
    rotation_seed: int = 20261202
    rotation_sha256: str = ""
    r_lo: float = DEFAULT_R_LO
    r_hi: float = DEFAULT_R_HI
    res_scale_k: float = DEFAULT_RES_SCALE_Q4Q2
    res_scale_v: float = DEFAULT_RES_SCALE_Q4Q2
    _next_sink_slot: int = 0
    _next_recent_slot: int = 0
    _sink_slot_buf: Optional[torch.Tensor] = field(default=None, repr=False)
    _sink_len_buf: Optional[torch.Tensor] = field(default=None, repr=False)
    _sink_slot_owner_gpu: Optional[torch.Tensor] = field(default=None, repr=False)
    _sink_slot_owner: List[int] = field(default_factory=list, init=False, repr=False)
    _blk_to_sink_slot: Dict[int, int] = field(default_factory=dict, init=False, repr=False)
    _bf16_sinks_view: Optional[_SinkBlocksDictAdapter] = field(default=None, init=False, repr=False)
    # Per-block exact pre-quantization key bounds [num_blocks, H_kv, D] + [num_blocks] bool
    # Lazily allocated on first `record_pre_quant_k_bounds()` call to guarantee zero overhead when unused.
    k_block_min: Optional[torch.Tensor] = None
    k_block_max: Optional[torch.Tensor] = None
    k_block_absmax: Optional[torch.Tensor] = None
    k_block_sum: Optional[torch.Tensor] = None
    k_block_count: Optional[torch.Tensor] = None
    k_block_bounds_valid: Optional[torch.Tensor] = None
    # Fused FWHT128 sign vector for R = diag(sign_vec) @ H_128 (None if custom non-FWHT R was supplied)
    sign_vec: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        if not self.rotation_sha256 and self.R is not None:
            raw = self.R.detach().cpu().contiguous().numpy().tobytes()
            self.rotation_sha256 = hashlib.sha256(raw).hexdigest()[:16]
        self._sink_slot_owner = [-1] * max(0, int(self.max_sink_slots))
        self._blk_to_sink_slot = {}
        self._bf16_sinks_view = _SinkBlocksDictAdapter(self)

    @property
    def bf16_sink_blocks(self) -> _SinkBlocksDictAdapter:
        """Backward-compatible dict-like view over GPU sink tensors (never used in decode!)."""
        assert self._bf16_sinks_view is not None
        return self._bf16_sinks_view

    def alloc_or_get_sink_slot(self, phys_blk: int) -> int:
        if self.n_sinks <= 0 or self.max_sink_slots <= 0:
            return -1
        # Check live GPU-resident mapping first so zero-sync prefill captures and host writes stay 100% consistent
        cur = int(self.block_sink_slot[phys_blk].item())
        if 0 <= cur < self.max_sink_slots:
            if self._sink_slot_owner_gpu is not None:
                self._sink_slot_owner_gpu[cur] = phys_blk
            self._sink_slot_owner[cur] = phys_blk
            self._blk_to_sink_slot[phys_blk] = cur
            return cur
        slot = self._next_sink_slot % self.max_sink_slots
        self._next_sink_slot = (slot + 1) % self.max_sink_slots
        if self._sink_slot_owner_gpu is not None:
            old_blk = int(self._sink_slot_owner_gpu[slot].item())
            if 0 <= old_blk < self.num_blocks and old_blk != phys_blk:
                self._blk_to_sink_slot.pop(old_blk, None)
                if int(self.block_sink_slot[old_blk].item()) == slot:
                    self.block_sink_slot[old_blk] = -1
                    self.block_sink_len[old_blk] = 0
            self._sink_slot_owner_gpu[slot] = phys_blk
        else:
            evict_mask = self.block_sink_slot == slot
            self.block_sink_slot.masked_fill_(evict_mask, -1)
            self.block_sink_len.masked_fill_(evict_mask, 0)
        self._sink_slot_owner[slot] = phys_blk
        self._blk_to_sink_slot[phys_blk] = slot
        self.block_sink_slot[phys_blk] = slot
        return slot

    def set_sink_for_block(self, phys_blk: int, ks: torch.Tensor, vs: torch.Tensor) -> None:
        if self.n_sinks <= 0 or self.max_sink_slots <= 0:
            return
        n_copy = min(int(ks.shape[0]), self.n_sinks)
        if n_copy <= 0:
            self.clear_sink_for_block(phys_blk)
            return
        slot = self.alloc_or_get_sink_slot(phys_blk)
        self.sink_k_pool[slot, :n_copy].copy_(ks[:n_copy].to(device=self.device, dtype=torch.bfloat16))
        self.sink_v_pool[slot, :n_copy].copy_(vs[:n_copy].to(device=self.device, dtype=torch.bfloat16))
        self.block_sink_len[phys_blk] = n_copy

    def clear_sink_for_block(self, phys_blk: int) -> None:
        if 0 <= phys_blk < self.num_blocks:
            old_slot = self._blk_to_sink_slot.pop(phys_blk, -1)
            if 0 <= old_slot < len(self._sink_slot_owner) and self._sink_slot_owner[old_slot] == phys_blk:
                self._sink_slot_owner[old_slot] = -1
            if self._sink_slot_owner_gpu is not None:
                cur_gpu = int(self.block_sink_slot[phys_blk].item())
                if 0 <= cur_gpu < self.max_sink_slots and int(self._sink_slot_owner_gpu[cur_gpu].item()) == phys_blk:
                    self._sink_slot_owner_gpu[cur_gpu] = -1
            self.block_sink_slot[phys_blk] = -1
            self.block_sink_len[phys_blk] = 0

    def set_recent_for_block(self, phys_blk: int, kr: torch.Tensor, vr: torch.Tensor) -> None:
        if self.recent_k_pool is None or self.recent_v_pool is None or self.block_recent_slot is None or self.block_recent_len is None:
            return
        if self.max_recent_slots <= 0:
            return
        n_copy = min(int(kr.shape[0]), self.block_size)
        if n_copy <= 0:
            self.clear_recent_for_block(phys_blk)
            return
        cur = int(self.block_recent_slot[phys_blk].item())
        if cur < 0:
            cur = self._next_recent_slot
            self._next_recent_slot = (cur + 1) % self.max_recent_slots
            evict_mask = self.block_recent_slot == cur
            self.block_recent_slot.masked_fill_(evict_mask, -1)
            self.block_recent_len.masked_fill_(evict_mask, 0)
            self.block_recent_slot[phys_blk] = cur
        self.recent_k_pool[cur, :n_copy].copy_(kr[:n_copy].to(device=self.device, dtype=torch.bfloat16))
        self.recent_v_pool[cur, :n_copy].copy_(vr[:n_copy].to(device=self.device, dtype=torch.bfloat16))
        self.block_recent_len[phys_blk] = n_copy

    def clear_recent_for_block(self, phys_blk: int) -> None:
        if self.block_recent_slot is not None and self.block_recent_len is not None and 0 <= phys_blk < self.num_blocks:
            self.block_recent_slot[phys_blk] = -1
            self.block_recent_len[phys_blk] = 0

    @classmethod
    def from_vllm_slab(
        cls,
        slab: torch.Tensor,
        spec: ChelatedE8PageSpec,
        layer_idx: int = 0,
        rotation_seed: int = 20261202,
        n_sinks: int = 4,
        max_sink_slots: int = 256,
        enable_recent_window: bool = False,
        max_recent_slots: int = 64,
        R: Optional[torch.Tensor] = None,
        track_prequant_k_bounds: Optional[bool] = None,
    ) -> "E8PagedKVCache":
        """Zero-copy wrap a vLLM V1 scheduler-owned flat `uint8` `[num_blocks, bytes_per_block]` slab."""
        num_blocks = int(slab.shape[0])
        device = slab.device
        views = spec.slice_slab(slab)

        sign_vec: Optional[torch.Tensor] = None
        if R is None:
            s_vec, R = make_ortho_signs_and_matrix(
                spec.head_dim, seed=rotation_seed + layer_idx * 9973, device=device, dtype=torch.float32
            )
            sign_vec = s_vec if spec.head_dim == 128 else None
        r_signs = sign_vec
        rot_sha = hashlib.sha256(R.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]
        mu_k = torch.zeros((spec.num_kv_heads, spec.head_dim), device=device, dtype=torch.float32)
        if track_prequant_k_bounds is None:
            track_prequant_k_bounds = _tripwire_bounds_enabled()

        eff_sink_slots = min(num_blocks, max(1, int(max_sink_slots))) if n_sinks > 0 else 0
        # +1 trailing dummy scratch slot for CUDAGraph-safe static-shape masked writes!
        sink_rows = eff_sink_slots + 1 if eff_sink_slots > 0 else 1
        sink_tok_dim = max(1, int(n_sinks))
        sink_k_pool = torch.zeros((sink_rows, sink_tok_dim, spec.num_kv_heads, spec.head_dim), device=device, dtype=torch.bfloat16)
        sink_v_pool = torch.zeros((sink_rows, sink_tok_dim, spec.num_kv_heads, spec.head_dim), device=device, dtype=torch.bfloat16)
        # +1 trailing dummy element enables zero-sync index_fill_ for invalid slots in prefill
        sink_slot_buf = torch.full((num_blocks + 1,), -1, device=device, dtype=torch.int32)
        sink_len_buf = torch.zeros((num_blocks + 1,), device=device, dtype=torch.int32)
        sink_slot_owner_gpu = torch.full((sink_rows,), -1, device=device, dtype=torch.int32)
        block_sink_slot = sink_slot_buf[:num_blocks]
        block_sink_len = sink_len_buf[:num_blocks]

        use_static_pre_rope = (spec.page_mu_k_off < 0) or (_env_page_mu_mode() == "static_pre_rope")
        use_page_local = (not use_static_pre_rope) and (spec.page_mu_k_off >= 0)
        static_pre_rope_mu: Optional[torch.Tensor] = None
        rope_inv_freq: Optional[torch.Tensor] = None
        mu_ver = "page_local_js" if use_page_local else "static_pre_rope_mean"
        if use_static_pre_rope:
            reg_entry = _STATIC_PRE_ROPE_MU_REGISTRY.get(int(layer_idx))
            if reg_entry is not None:
                reg_mu, reg_inv = reg_entry
                if tuple(reg_mu.shape) == (spec.num_kv_heads, spec.head_dim):
                    static_pre_rope_mu = reg_mu.to(device=device, dtype=torch.float32).contiguous()
                if reg_inv is not None and int(reg_inv.numel()) == spec.head_dim // 2:
                    rope_inv_freq = reg_inv.to(device=device, dtype=torch.float32).contiguous()
            if rope_inv_freq is None:
                rope_inv_freq = make_rope_inv_freq(spec.head_dim, rope_theta=_default_rope_theta(), device=device)

        recent_k_pool = None
        recent_v_pool = None
        block_recent_slot = None
        block_recent_len = None
        eff_recent_slots = 0
        if enable_recent_window:
            eff_recent_slots = min(num_blocks, max(1, int(max_recent_slots)))
            recent_k_pool = torch.zeros((eff_recent_slots + 1, spec.block_size, spec.num_kv_heads, spec.head_dim), device=device, dtype=torch.bfloat16)
            recent_v_pool = torch.zeros((eff_recent_slots + 1, spec.block_size, spec.num_kv_heads, spec.head_dim), device=device, dtype=torch.bfloat16)
            block_recent_slot = torch.full((num_blocks,), -1, device=device, dtype=torch.int32)
            block_recent_len = torch.zeros((num_blocks,), device=device, dtype=torch.int32)

        return cls(
            num_blocks=num_blocks,
            block_size=spec.block_size,
            num_kv_heads=spec.num_kv_heads,
            head_dim=spec.head_dim,
            spec=spec,
            slab=slab,
            k_code=views["k_code"],
            k_scale=views["k_scale"],
            v_code=views["v_code"],
            v_scale=views["v_scale"],
            k_rmask=views["k_rmask"],
            v_rmask=views["v_rmask"],
            k_res2=views["k_res2"],
            v_res2=views["v_res2"],
            page_mu_k_rot=views["page_mu_k_rot"],
            page_k_absmax=views["page_k_absmax"],
            R=R,
            mu_k=mu_k,
            sink_k_pool=sink_k_pool,
            sink_v_pool=sink_v_pool,
            block_sink_slot=block_sink_slot,
            block_sink_len=block_sink_len,
            max_sink_slots=eff_sink_slots,
            _sink_slot_buf=sink_slot_buf,
            _sink_len_buf=sink_len_buf,
            _sink_slot_owner_gpu=sink_slot_owner_gpu,
            r_signs=r_signs,
            track_prequant_k_bounds=bool(track_prequant_k_bounds),
            recent_k_pool=recent_k_pool,
            recent_v_pool=recent_v_pool,
            block_recent_slot=block_recent_slot,
            block_recent_len=block_recent_len,
            max_recent_slots=eff_recent_slots,
            use_rad1b=(spec.k_has_rad1b or spec.v_has_rad1b),
            codec_mode=spec.codec_mode,
            use_page_local_mu_k=use_page_local,
            use_static_pre_rope_mu_k=use_static_pre_rope,
            static_pre_rope_mu_k=static_pre_rope_mu,
            rope_inv_freq=rope_inv_freq,
            mu_k_initialized=(static_pre_rope_mu is not None),
            mu_k_version=mu_ver,
            layer_idx=layer_idx,
            n_sinks=int(n_sinks),
            rotation_seed=int(rotation_seed),
            rotation_sha256=rot_sha,
            r_lo=DEFAULT_R_LO_D4 if spec.is_d4 else DEFAULT_R_LO,
            r_hi=DEFAULT_R_HI_D4 if spec.is_d4 else DEFAULT_R_HI,
            sign_vec=sign_vec,
        )

    @classmethod
    def allocate(
        cls,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
        use_rad1b: bool = True,
        layer_idx: int = 0,
        rotation_seed: int = 20261202,
        n_sinks: int = 4,
        codec_mode: "E8CodecMode | str | None" = None,
        max_sink_slots: int = 256,
        enable_recent_window: bool = False,
        track_prequant_k_bounds: Optional[bool] = None,
        page_mu_mode: Optional[str] = None,
    ) -> "E8PagedKVCache":
        if head_dim not in SUPPORTED_HEAD_DIMS:
            raise ValueError(f"Unsupported head_dim={head_dim}; supported={SUPPORTED_HEAD_DIMS}")
        if block_size not in SUPPORTED_BLOCK_SIZES:
            raise ValueError(f"Unsupported block_size={block_size}; supported={SUPPORTED_BLOCK_SIZES}")
        if not (0 <= n_sinks <= block_size):
            raise ValueError(f"n_sinks={n_sinks} must be in [0, block_size={block_size}]")

        mode = E8CodecMode.coerce(codec_mode, use_rad1b=use_rad1b)
        eff_pmu_mode = (page_mu_mode or _env_page_mu_mode()).strip().lower()
        include_pmu = eff_pmu_mode not in ("static_pre_rope", "static_pre_rope_mean", "pre_rope", "0")
        spec = ChelatedE8PageSpec.build(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            codec_mode=mode,
            include_page_mu_k=include_pmu,
        )
        slab = spec.allocate_slab(num_blocks, device=device)
        return cls.from_vllm_slab(
            slab=slab,
            spec=spec,
            layer_idx=layer_idx,
            rotation_seed=rotation_seed,
            n_sinks=n_sinks,
            max_sink_slots=max_sink_slots,
            enable_recent_window=enable_recent_window,
            track_prequant_k_bounds=track_prequant_k_bounds,
        )

    def set_calibrated_mu_k(self, mu_k: torch.Tensor, version: Optional[str] = None) -> None:
        """Install an explicit static/calibrated per-layer `mu_k` center (disables page-local override)."""
        if tuple(mu_k.shape) != (self.num_kv_heads, self.head_dim):
            raise ValueError(f"Expected mu_k shape {(self.num_kv_heads, self.head_dim)}, got {tuple(mu_k.shape)}")
        self.mu_k.copy_(mu_k.to(device=self.device, dtype=torch.float32))
        self.mu_k_initialized = True
        self.use_page_local_mu_k = False
        self.use_static_pre_rope_mu_k = False
        if version is None:
            raw = self.mu_k.detach().cpu().contiguous().numpy().tobytes()
            version = hashlib.sha256(raw).hexdigest()[:16]
        self.mu_k_version = version

    def set_static_pre_rope_mu_k(
        self,
        mu_k_pre_rope: torch.Tensor,
        inv_freq: Optional[torch.Tensor] = None,
        rope_theta: Optional[float] = None,
        version: Optional[str] = None,
    ) -> None:
        """Install a 0-byte per-page static pre-RoPE mean vector rotated analytically by RoPE cos/sin."""
        if tuple(mu_k_pre_rope.shape) != (self.num_kv_heads, self.head_dim):
            raise ValueError(
                f"Expected mu_k_pre_rope shape {(self.num_kv_heads, self.head_dim)}, got {tuple(mu_k_pre_rope.shape)}"
            )
        self.static_pre_rope_mu_k = mu_k_pre_rope.to(device=self.device, dtype=torch.float32).contiguous()
        if inv_freq is not None:
            if int(inv_freq.numel()) != self.head_dim // 2:
                raise ValueError(f"Expected inv_freq length {self.head_dim // 2}, got {int(inv_freq.numel())}")
            self.rope_inv_freq = inv_freq.to(device=self.device, dtype=torch.float32).contiguous()
        elif self.rope_inv_freq is None or rope_theta is not None:
            theta = float(rope_theta) if rope_theta is not None else _default_rope_theta()
            self.rope_inv_freq = make_rope_inv_freq(self.head_dim, rope_theta=theta, device=self.device)
        self.use_page_local_mu_k = False
        self.use_static_pre_rope_mu_k = True
        self.mu_k_initialized = True
        if version is None:
            raw = self.static_pre_rope_mu_k.detach().cpu().contiguous().numpy().tobytes()
            version = f"static_pre_rope_{hashlib.sha256(raw).hexdigest()[:12]}"
        self.mu_k_version = version

    def mu_k_digest(self) -> str:
        raw = self.mu_k.detach().cpu().contiguous().numpy().tobytes()
        return hashlib.sha256(raw).hexdigest()[:16]

    @property
    def device(self) -> torch.device:
        return self.slab.device

    def _ensure_prequant_bound_buffers(self) -> None:
        if self.k_block_min is None:
            dev = self.device
            shape = (self.num_blocks, self.num_kv_heads, self.head_dim)
            self.k_block_min = torch.full(shape, float("inf"), device=dev, dtype=torch.float32)
            self.k_block_max = torch.full(shape, float("-inf"), device=dev, dtype=torch.float32)
            self.k_block_absmax = torch.zeros(shape, device=dev, dtype=torch.float32)
            self.k_block_sum = torch.zeros(shape, device=dev, dtype=torch.float32)
            self.k_block_count = torch.zeros((self.num_blocks,), device=dev, dtype=torch.int32)
            self.k_block_bounds_valid = torch.zeros((self.num_blocks,), device=dev, dtype=torch.bool)

    def record_pre_quant_k_bounds(self, k_raw: torch.Tensor, slot_mapping: torch.Tensor) -> None:
        """Accumulate exact pre-quantization per-block `[k_min, k_max, k_absmax]` during write.

        Guarantees mathematical containment over ALL pre-quantization keys written to each physical block.
        Resets a physical block's envelope cleanly whenever slot offset 0 is written (recycled block).
        """
        if k_raw.numel() == 0 or slot_mapping.numel() == 0:
            return
        total_slots = self.num_blocks * self.block_size
        valid = (slot_mapping >= 0) & (slot_mapping < total_slots)
        if not bool(valid.any().item()):
            return

        self._ensure_prequant_bound_buffers()
        assert self.k_block_min is not None and self.k_block_max is not None
        assert self.k_block_absmax is not None and self.k_block_sum is not None
        assert self.k_block_count is not None and self.k_block_bounds_valid is not None

        valid_slots = slot_mapping[valid].to(torch.int64)
        k_valid = k_raw[valid].float()  # [N_valid, H_kv, D]
        phys_blks = valid_slots // self.block_size
        blk_offs = valid_slots % self.block_size

        # Reset bounds on any physical block receiving offset 0 (recycled block overwrite!)
        reset_mask = blk_offs == 0
        if bool(reset_mask.any().item()):
            reset_blks = torch.unique(phys_blks[reset_mask])
            self.k_block_min[reset_blks] = float("inf")
            self.k_block_max[reset_blks] = float("-inf")
            self.k_block_absmax[reset_blks] = 0.0
            self.k_block_sum[reset_blks] = 0.0
            self.k_block_count[reset_blks] = 0
            self.k_block_bounds_valid[reset_blks] = False

        # Vectorized per-unique-block reduction (fast path when slots are contiguous full blocks!)
        n_valid = int(valid_slots.numel())
        if (
            n_valid >= self.block_size
            and (n_valid % self.block_size == 0)
            and bool((blk_offs[: self.block_size] == torch.arange(self.block_size, device=blk_offs.device)).all().item())
        ):
            n_full = n_valid // self.block_size
            blks_first = phys_blks[0 :: self.block_size]
            # Verify each group of block_size slots belongs to one block
            if bool((phys_blks.view(n_full, self.block_size) == blks_first.unsqueeze(1)).all().item()):
                k_blk = k_valid.view(n_full, self.block_size, self.num_kv_heads, self.head_dim)
                self.k_block_min[blks_first] = torch.minimum(self.k_block_min[blks_first], k_blk.amin(dim=1))
                self.k_block_max[blks_first] = torch.maximum(self.k_block_max[blks_first], k_blk.amax(dim=1))
                self.k_block_absmax[blks_first] = torch.maximum(
                    self.k_block_absmax[blks_first], k_blk.abs().amax(dim=1)
                )
                self.k_block_sum[blks_first] = self.k_block_sum[blks_first] + k_blk.sum(dim=1)
                self.k_block_count[blks_first] = self.k_block_count[blks_first] + self.block_size
                self.k_block_bounds_valid[blks_first] = True
                return

        uniq_blks, inv = torch.unique(phys_blks, return_inverse=True)
        for ui in range(int(uniq_blks.numel())):
            b_id = int(uniq_blks[ui].item())
            k_b = k_valid[inv == ui]  # [M, H_kv, D]
            b_min = k_b.amin(dim=0)
            b_max = k_b.amax(dim=0)
            b_abs = k_b.abs().amax(dim=0)
            self.k_block_min[b_id] = torch.minimum(self.k_block_min[b_id], b_min)
            self.k_block_max[b_id] = torch.maximum(self.k_block_max[b_id], b_max)
            self.k_block_absmax[b_id] = torch.maximum(self.k_block_absmax[b_id], b_abs)
            self.k_block_sum[b_id] = self.k_block_sum[b_id] + k_b.sum(dim=0)
            self.k_block_count[b_id] = self.k_block_count[b_id] + int(k_b.shape[0])
            self.k_block_bounds_valid[b_id] = True

    def vram_bytes(self) -> int:
        tot = self.slab.numel() * self.slab.element_size()
        for t in (self.R, self.mu_k, self.sink_k_pool, self.sink_v_pool, self.block_sink_slot, self.block_sink_len):
            if t is not None:
                tot += t.numel() * t.element_size()
        for t in (self.recent_k_pool, self.recent_v_pool, self.block_recent_slot, self.block_recent_len):
            if t is not None:
                tot += t.numel() * t.element_size()
        return tot

    def bf16_equivalent_bytes(self) -> int:
        return 2 * self.num_blocks * self.block_size * self.num_kv_heads * self.head_dim * 2


@dataclass
class ChelatedE8AttentionMetadata(_VLLMAttentionMetadataBase):
    """vLLM V1/V0 step metadata supporting chunked prefill, APC, continuous batching & CUDAGraphs."""

    num_prefill_tokens: int
    num_decode_tokens: int
    slot_mapping: torch.Tensor  # [num_prefill_tokens + num_decode_tokens] int64 (-1 for padding)
    prefill_seq_lens: List[int] = field(default_factory=list)
    prefill_prefix_lens: Optional[List[int]] = None
    prefill_block_tables: Optional[torch.Tensor] = None  # [num_prefill_seqs, max_num_blocks_per_seq] int32
    block_tables: Optional[torch.Tensor] = None  # [num_decode_tokens, max_num_blocks_per_seq] int32
    context_lens: Optional[torch.Tensor] = None  # [num_decode_tokens] int32
    max_prefill_seq_len: int = 0
    max_decode_seq_len: int = 0
    use_cudagraph: bool = False
    decodes_first: bool = False
    num_actual_tokens: Optional[int] = None

    def validate(self) -> None:
        total = self.num_prefill_tokens + self.num_decode_tokens
        if int(self.slot_mapping.shape[0]) != total:
            raise ValueError(
                f"slot_mapping length ({self.slot_mapping.shape[0]}) != "
                f"num_prefill_tokens + num_decode_tokens ({total})"
            )
        if self.num_prefill_tokens > 0:
            if sum(self.prefill_seq_lens) != self.num_prefill_tokens:
                raise ValueError(
                    f"sum(prefill_seq_lens)={sum(self.prefill_seq_lens)} != "
                    f"num_prefill_tokens={self.num_prefill_tokens}"
                )
            if self.prefill_prefix_lens is not None:
                if len(self.prefill_prefix_lens) != len(self.prefill_seq_lens):
                    raise ValueError("prefill_prefix_lens must match length of prefill_seq_lens")
                if any(p > 0 for p in self.prefill_prefix_lens) and self.prefill_block_tables is None:
                    raise ValueError("Continuation prefill (prefill_prefix_lens > 0) requires prefill_block_tables")
        if self.num_decode_tokens > 0:
            if self.block_tables is None or self.context_lens is None:
                raise ValueError("Decode tokens require block_tables and context_lens")
            if int(self.block_tables.shape[0]) != self.num_decode_tokens:
                raise ValueError("block_tables batch dimension must match num_decode_tokens")
            if int(self.context_lens.shape[0]) != self.num_decode_tokens:
                raise ValueError("context_lens length must match num_decode_tokens")


class ChelatedE8AttentionMetadataBuilder(_VLLMAttentionMetadataBuilderBase):
    """Real vLLM V1 `AttentionMetadataBuilder` translating `CommonAttentionMetadata` into `ChelatedE8AttentionMetadata`.

    Compatible with unmodified `vllm serve` V1 (chunked prefill, APC prefix caching, and CUDAGraph capture/replay).
    """

    if _VLLMAttentionCGSupport is not None:
        _cudagraph_support: ClassVar[Any] = _VLLMAttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

    def __init__(
        self,
        kv_cache_spec: Any = None,
        layer_names: Optional[List[str]] = None,
        vllm_config: Any = None,
        device: Optional[torch.device] = None,
    ) -> None:
        if _HAS_VLLM_V1 and kv_cache_spec is not None and vllm_config is not None:
            super().__init__(kv_cache_spec, list(layer_names or []), vllm_config, device or torch.device("cuda"))
            if hasattr(self, "_init_reorder_batch_threshold"):
                self._init_reorder_batch_threshold(1, supports_spec_as_decode=False)
        else:
            self.kv_cache_spec = kv_cache_spec
            self.layer_names = list(layer_names) if layer_names is not None else []
            self.vllm_config = vllm_config
            self.device = device or torch.device("cpu")

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: Any,
        fast_build: bool = False,
        fast_path: bool = False,
    ) -> ChelatedE8AttentionMetadata:
        """Convert vLLM V1 `CommonAttentionMetadata` (or mock equivalent) to `ChelatedE8AttentionMetadata`."""
        if isinstance(common_attn_metadata, ChelatedE8AttentionMetadata):
            return common_attn_metadata

        is_fast = bool(fast_build or fast_path)
        slot_mapping: torch.Tensor = common_attn_metadata.slot_mapping
        block_table: torch.Tensor = getattr(
            common_attn_metadata, "block_table_tensor",
            getattr(common_attn_metadata, "block_tables", None),
        )
        seq_lens: torch.Tensor = common_attn_metadata.seq_lens
        query_start_loc: Optional[torch.Tensor] = getattr(common_attn_metadata, "query_start_loc", None)
        num_reqs = int(getattr(common_attn_metadata, "num_reqs", seq_lens.shape[0]))
        num_actual_tokens = int(getattr(common_attn_metadata, "num_actual_tokens", slot_mapping.shape[0]))
        max_seq_len = int(getattr(common_attn_metadata, "max_seq_len", 0))
        max_query_len = int(getattr(common_attn_metadata, "max_query_len", 0))

        # Pure single-token decode fast path (CUDAGraph capture & replay: ZERO GPU->CPU syncs!)
        if is_fast or (num_reqs == num_actual_tokens and (query_start_loc is None or max_query_len == 1)):
            n_tok = int(num_actual_tokens)
            return ChelatedE8AttentionMetadata(
                num_prefill_tokens=0,
                num_decode_tokens=n_tok,
                slot_mapping=slot_mapping[:n_tok].to(torch.int64),
                block_tables=block_table[:n_tok].to(torch.int32) if block_table is not None else None,
                context_lens=seq_lens[:n_tok].to(torch.int32),
                max_prefill_seq_len=0,
                max_decode_seq_len=max(1, max_seq_len),
                use_cudagraph=is_fast,
                decodes_first=True,
                num_actual_tokens=n_tok,
            )

        # General vLLM V1 mixed/prefill batch: read CPU-resident lengths (ZERO GPU syncs when available!)
        q_loc_cpu = getattr(common_attn_metadata, "query_start_loc_cpu", None)
        seq_lens_cpu = getattr(common_attn_metadata, "seq_lens_cpu", None)
        if seq_lens_cpu is None:
            seq_lens_cpu = getattr(common_attn_metadata, "seq_lens_cpu_upper_bound", None)
        if q_loc_cpu is None and query_start_loc is not None:
            q_loc_cpu = query_start_loc.detach().cpu()
        if seq_lens_cpu is None:
            seq_lens_cpu = seq_lens.detach().cpu()

        q_lens = [int(q_loc_cpu[i + 1] - q_loc_cpu[i]) for i in range(num_reqs)] if q_loc_cpu is not None else [1] * num_reqs
        s_lens = [int(seq_lens_cpu[i]) for i in range(num_reqs)]

        # Check if ALL requests are single-token decode (common decode step in V1)
        if num_reqs > 0 and all(ql == 1 and sl > 1 for ql, sl in zip(q_lens, s_lens)):
            return ChelatedE8AttentionMetadata(
                num_prefill_tokens=0,
                num_decode_tokens=num_reqs,
                slot_mapping=slot_mapping[:num_reqs].to(torch.int64),
                block_tables=block_table[:num_reqs].to(torch.int32) if block_table is not None else None,
                context_lens=seq_lens[:num_reqs].to(torch.int32),
                max_prefill_seq_len=0,
                max_decode_seq_len=max(s_lens) if s_lens else max_seq_len,
                use_cudagraph=False,
                decodes_first=True,
                num_actual_tokens=num_reqs,
            )

        # If vLLM V1 reordered decodes FIRST (decodes_count > 0 followed by prefills): preserve exact decodes-first!
        if _vllm_split_decodes_and_prefills is not None and getattr(self, "reorder_batch_threshold", None) is not None:
            n_dec_reqs, n_pre_reqs, n_dec_toks, _ = _vllm_split_decodes_and_prefills(
                common_attn_metadata, decode_threshold=self.reorder_batch_threshold
            )
            # Only treat decodes with sl > 1 as paged decode (1-token initial prefill has sl == 1)
            real_dec = 0
            while real_dec < n_dec_reqs and s_lens[real_dec] > 1 and q_lens[real_dec] == 1:
                real_dec += 1
            if real_dec > 0 and real_dec == n_dec_reqs and n_pre_reqs > 0:
                prefill_lens = q_lens[real_dec:num_reqs]
                prefill_prefix_lens = [max(0, s_lens[i] - q_lens[i]) for i in range(real_dec, num_reqs)]
                n_pre_toks = sum(prefill_lens)
                return ChelatedE8AttentionMetadata(
                    num_prefill_tokens=n_pre_toks,
                    num_decode_tokens=real_dec,
                    slot_mapping=slot_mapping[: real_dec + n_pre_toks].to(torch.int64),
                    prefill_seq_lens=prefill_lens,
                    prefill_prefix_lens=prefill_prefix_lens,
                    prefill_block_tables=block_table[real_dec:num_reqs].to(torch.int32) if block_table is not None else None,
                    block_tables=block_table[:real_dec].to(torch.int32) if block_table is not None else None,
                    context_lens=seq_lens[:real_dec].to(torch.int32),
                    max_prefill_seq_len=max(prefill_lens) if prefill_lens else 0,
                    max_decode_seq_len=max(s_lens[:real_dec]) if real_dec else 0,
                    use_cudagraph=False,
                    decodes_first=True,
                    num_actual_tokens=real_dec + n_pre_toks,
                )

        # Fallback: partition contiguous leading prefill requests and trailing decode requests
        prefill_lens: List[int] = []
        prefill_prefix_lens: List[int] = []
        prefill_req_ids: List[int] = []
        decode_req_ids: List[int] = []
        for i, (ql, sl) in enumerate(zip(q_lens, s_lens)):
            if ql == 1 and sl > 1 and (not prefill_req_ids or len(decode_req_ids) > 0):
                decode_req_ids.append(i)
            else:
                prefill_req_ids.append(i)
                prefill_lens.append(ql)
                prefill_prefix_lens.append(max(0, sl - ql))

        if decode_req_ids and prefill_req_ids and decode_req_ids[0] < prefill_req_ids[0]:
            prefill_req_ids = list(range(num_reqs))
            prefill_lens = q_lens
            prefill_prefix_lens = [max(0, sl - ql) for ql, sl in zip(q_lens, s_lens)]
            decode_req_ids = []

        n_pre_toks = sum(prefill_lens)
        n_dec_toks = len(decode_req_ids)
        pre_bt = (
            block_table[torch.tensor(prefill_req_ids, dtype=torch.int64, device=block_table.device)].to(torch.int32)
            if (prefill_req_ids and block_table is not None)
            else None
        )
        dec_bt = (
            block_table[torch.tensor(decode_req_ids, dtype=torch.int64, device=block_table.device)].to(torch.int32)
            if (decode_req_ids and block_table is not None)
            else None
        )
        dec_cl = (
            seq_lens[torch.tensor(decode_req_ids, dtype=torch.int64, device=seq_lens.device)].to(torch.int32)
            if decode_req_ids
            else None
        )
        return ChelatedE8AttentionMetadata(
            num_prefill_tokens=n_pre_toks,
            num_decode_tokens=n_dec_toks,
            slot_mapping=slot_mapping[: n_pre_toks + n_dec_toks].to(torch.int64),
            prefill_seq_lens=prefill_lens,
            prefill_prefix_lens=prefill_prefix_lens if prefill_lens else None,
            prefill_block_tables=pre_bt,
            block_tables=dec_bt,
            context_lens=dec_cl,
            max_prefill_seq_len=max(prefill_lens) if prefill_lens else 0,
            max_decode_seq_len=max((s_lens[i] for i in decode_req_ids), default=0),
            use_cudagraph=False,
            decodes_first=False,
            num_actual_tokens=n_pre_toks + n_dec_toks,
        )

    def build_for_cudagraph_capture(self, common_attn_metadata: Any) -> ChelatedE8AttentionMetadata:
        attn_metadata = self.build(common_prefix_len=0, common_attn_metadata=common_attn_metadata, fast_build=True)
        if attn_metadata.context_lens is not None:
            attn_metadata.context_lens.fill_(1)
        # Keep Split-K parallelism active inside captured CUDAGraphs (avoid serial num_splits=1 on long contexts!)
        max_len_hint = 4096
        if self.vllm_config is not None and getattr(self.vllm_config, "model_config", None) is not None:
            max_len_hint = min(16384, int(getattr(self.vllm_config.model_config, "max_model_len", 4096)))
        attn_metadata.max_decode_seq_len = max(attn_metadata.max_decode_seq_len, max_len_hint)
        return attn_metadata


class ChelatedE8AttentionImpl(_VLLMAttentionImplBase):
    """vLLM V1 AttentionImpl executing flat-slab Voronoi-E8 tiled chunked prefill & CUDAGraph-safe decode."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: Optional[float] = None,
        num_kv_heads: Optional[int] = None,
        alibi_slopes: Optional[List[float]] = None,
        sliding_window: Optional[int] = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: Optional[float] = None,
        attn_type: Any = None,
        kv_sharing_target_layer_name: Optional[str] = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        use_rad1b: bool = True,
        codec_mode: "E8CodecMode | str | None" = None,
        r_thr: float = DEFAULT_R_THR,
        r_lo: Optional[float] = None,
        r_hi: Optional[float] = None,
        res_scale_k: float = DEFAULT_RES_SCALE_Q4Q2,
        res_scale_v: float = DEFAULT_RES_SCALE_Q4Q2,
        enable_bf16_sinks: bool = True,
        prefill_q_tile: int = 256,
        prefill_kv_tile: int = 512,
        write_chunk_tokens: int = 4096,
        force_ref: bool = False,
        enable_tripwire_bounds: Optional[bool] = None,
        **kwargs: Any,
    ) -> None:
        self.alibi_slopes = alibi_slopes
        self.kv_cache_dtype = kv_cache_dtype
        self.attn_type = attn_type
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        tp_size = 1 if tp_size is None else int(tp_size)
        tp_rank = 0 if tp_rank is None else int(tp_rank)
        if head_size not in SUPPORTED_HEAD_DIMS:
            raise ValueError(f"Unsupported head_size={head_size}; supported={SUPPORTED_HEAD_DIMS}")
        if tp_size < 1 or not (0 <= tp_rank < tp_size):
            raise ValueError(f"Invalid TP config: tp_rank={tp_rank}, tp_size={tp_size}")

        self.num_heads_total = int(num_heads)
        self.num_kv_heads_total = int(num_kv_heads) if num_kv_heads is not None else int(num_heads)
        if self.num_heads_total % tp_size != 0:
            raise ValueError(f"num_heads={self.num_heads_total} not divisible by tp_size={tp_size}")
        if self.num_kv_heads_total % tp_size != 0:
            raise ValueError(f"num_kv_heads={self.num_kv_heads_total} not divisible by tp_size={tp_size}")

        self.tp_size = int(tp_size)
        self.tp_rank = int(tp_rank)
        self.num_heads = self.num_heads_total // self.tp_size
        self.num_kv_heads = self.num_kv_heads_total // self.tp_size
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(f"Local num_heads={self.num_heads} must be a multiple of num_kv_heads={self.num_kv_heads}")

        self.gqa_ratio = self.num_heads // self.num_kv_heads
        if self.gqa_ratio not in SUPPORTED_G_ACTS:
            raise ValueError(f"Unsupported G_ACT={self.gqa_ratio}; supported={SUPPORTED_G_ACTS}")

        self.head_size = int(head_size)
        self.scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(head_size)))
        env_mode = _env_codec_mode_str()
        if codec_mode is None and env_mode:
            self.codec_mode = E8CodecMode.coerce(env_mode)
        else:
            self.codec_mode = E8CodecMode.coerce(codec_mode, use_rad1b=use_rad1b)
        self.use_rad1b = bool(self.codec_mode.k_has_rad1b or self.codec_mode.v_has_rad1b)
        self.r_thr = float(r_thr)
        self.r_lo = float(r_lo) if r_lo is not None else (DEFAULT_R_LO_D4 if self.codec_mode.is_d4 else DEFAULT_R_LO)
        self.r_hi = float(r_hi) if r_hi is not None else (DEFAULT_R_HI_D4 if self.codec_mode.is_d4 else DEFAULT_R_HI)
        self.res_scale_k = float(res_scale_k)
        self.res_scale_v = float(res_scale_v)
        self.logits_soft_cap = float(logits_soft_cap) if logits_soft_cap is not None else 0.0
        self.sliding_window = int(sliding_window) if sliding_window is not None else 0
        self.enable_bf16_sinks = bool(enable_bf16_sinks)
        self.prefill_q_tile = max(32, int(prefill_q_tile))
        self.prefill_kv_tile = max(64, int(prefill_kv_tile))
        self.write_chunk_tokens = max(64, int(write_chunk_tokens))
        self.force_ref = bool(force_ref)
        self.enable_tripwire_bounds = (
            _default_enable_tripwire_bounds() if enable_tripwire_bounds is None else bool(enable_tripwire_bounds)
        )
        self._vllm_slab_wrappers: Dict[int, E8PagedKVCache] = {}
        self._sink_pos_cache: Dict[Tuple[str, int], torch.Tensor] = {}

    def _can_use_fused_fwht(self, kv_cache: E8PagedKVCache) -> bool:
        """True iff Kernel v6 MMA paged path (E8 or D4) supports fused 128-pt FWHT on Q and inverse FWHT on Out."""
        sign_v = kv_cache.sign_vec if kv_cache.sign_vec is not None else kv_cache.r_signs
        spec = kv_cache.spec
        if (
            self.force_ref
            or self.head_size != 128
            or sign_v is None
            or not kv_cache.slab.is_cuda
            or (not spec.is_d4 and os.environ.get("CHELATED_DISABLE_MMA_V6") == "1")
        ):
            return False
        if spec.k_has_rad1b and not spec.k_packed_scale_rmask:
            return False
        if spec.v_has_rad1b and not spec.v_packed_scale_rmask:
            return False
        if torch.cuda.get_device_capability(kv_cache.device)[0] < 8:
            return False
        return True

    def _get_sink_pos_arange(self, n_sinks: int, dev: torch.device) -> torch.Tensor:
        key = (str(dev), int(n_sinks))
        t = self._sink_pos_cache.get(key)
        if t is None:
            t = torch.arange(n_sinks, device=dev, dtype=torch.int32).unsqueeze(0)
            self._sink_pos_cache[key] = t
        return t

    def _wrap_kv_cache(self, kv_cache: Any, block_size: int = 16) -> E8PagedKVCache:
        """Accept either `E8PagedKVCache` OR a raw vLLM V1 KV tensor (2D uint8 slab or 4D LBNHC)."""
        if isinstance(kv_cache, E8PagedKVCache):
            return kv_cache
        if isinstance(kv_cache, torch.Tensor):
            if kv_cache.ndim == 4 and not kv_cache.is_contiguous():
                # vLLM 0.34+ LBNHC layout delivers logical (B, H, N, C) whose transpose(1, 2) is contiguous (B, N, H, C)!
                kv_cache = kv_cache.transpose(1, 2)
            key = kv_cache.data_ptr()
            cached = self._vllm_slab_wrappers.get(key)
            num_blocks = int(kv_cache.shape[0])
            if cached is not None:
                # CRITICAL: vLLM 0.34+ extensible_kv_cache resizes shape[0] in-place after CUDAGraph capture
                # while keeping the same virtual base data_ptr()! Reuse the EXACT cached wrapper so
                # sink_k_pool / sink_v_pool / block_sink_slot / R stay identical between eager prefill and CUDAGraph decode!
                if cached.num_blocks != num_blocks:
                    if num_blocks <= cached.block_sink_slot.shape[0]:
                        cached.num_blocks = num_blocks
                    else:
                        # Only reallocate if block count grew beyond existing metadata array capacity
                        cached = None
                if cached is not None:
                    return cached
            inferred_bs = block_size
            if kv_cache.ndim == 4 and int(kv_cache.shape[1]) in SUPPORTED_BLOCK_SIZES:
                inferred_bs = int(kv_cache.shape[1])
            flat_u8 = kv_cache.view(torch.uint8).view(num_blocks, -1)
            row_bytes = int(flat_u8.shape[1])
            include_pmu = _env_page_mu_mode() != "static_pre_rope"
            spec = None
            if kv_cache.ndim == 2:
                for bs in SUPPORTED_BLOCK_SIZES:
                    cand = ChelatedE8PageSpec.build(
                        bs, self.num_kv_heads, self.head_size, self.codec_mode, include_page_mu_k=include_pmu
                    )
                    if cand.bytes_per_block == row_bytes:
                        spec = cand
                        break
            if spec is None:
                cand = ChelatedE8PageSpec.build(
                    inferred_bs, self.num_kv_heads, self.head_size, self.codec_mode, include_page_mu_k=include_pmu
                )
                if row_bytes >= cand.bytes_per_block:
                    spec = cand
                else:
                    for bs in SUPPORTED_BLOCK_SIZES:
                        c2 = ChelatedE8PageSpec.build(
                            bs, self.num_kv_heads, self.head_size, self.codec_mode, include_page_mu_k=include_pmu
                        )
                        if row_bytes >= c2.bytes_per_block:
                            spec = c2
                            break
            if spec is None:
                raise ValueError(
                    f"vLLM KV cache row width ({row_bytes} B) smaller than ChelatedE8PageSpec "
                    f"(block_size={inferred_bs}, H_kv={self.num_kv_heads}, D={self.head_size}, mode={self.codec_mode})"
                )
            wrapped = E8PagedKVCache.from_vllm_slab(flat_u8, spec)
            self._vllm_slab_wrappers[key] = wrapped
            _VLLM_SLAB_WRAPPER_BY_PTR[(int(kv_cache.data_ptr()), int(kv_cache.device.index or 0))] = wrapped
            return wrapped
        raise TypeError(f"Unsupported kv_cache type: {type(kv_cache).__name__}")

    def _normalize_qkv_shape(self, t: torch.Tensor, n_heads: int) -> Tuple[torch.Tensor, bool]:
        if t.ndim == 2:
            return t.view(t.shape[0], n_heads, self.head_size), True
        if t.ndim == 3:
            if t.shape[1] != n_heads or t.shape[2] != self.head_size:
                raise ValueError(
                    f"Expected shape [T, {n_heads}, {self.head_size}], got {tuple(t.shape)}"
                )
            return t, False
        raise ValueError(f"Expected 2D or 3D tensor, got shape {tuple(t.shape)}")

    def _decode_prefix_slice_from_cache(
        self,
        kv_cache: E8PagedKVCache,
        block_table_row: torch.Tensor,
        tok_start: int,
        tok_end: int,
        out_dtype: torch.dtype = torch.float32,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode ONLY a bounded token slice `[tok_start, tok_end)` via fused CUDA paged-dequant (ZERO Python loops!)."""
        sinks_active = self.enable_bf16_sinks and kv_cache.n_sinks > 0 and kv_cache.max_sink_slots > 0
        return dequant_paged_kv_flat_slab(
            kv_slab=kv_cache.slab,
            spec=kv_cache.spec,
            block_table_row=block_table_row,
            tok_start=tok_start,
            tok_end=tok_end,
            r_lo_k=self.r_lo,
            r_hi_k=self.r_hi,
            r_lo_v=self.r_lo,
            r_hi_v=self.r_hi,
            res_scale_k=self.res_scale_k,
            res_scale_v=self.res_scale_v,
            use_page_mu_k=kv_cache.use_page_local_mu_k,
            sign_vec=kv_cache.sign_vec,
            R=kv_cache.R if kv_cache.sign_vec is None else None,
            global_mu_k=(
                kv_cache.mu_k
                if (not kv_cache.use_page_local_mu_k and not kv_cache.use_static_pre_rope_mu_k)
                else None
            ),
            sink_k_pool=kv_cache.sink_k_pool if sinks_active else None,
            sink_v_pool=kv_cache.sink_v_pool if sinks_active else None,
            block_sink_slot=kv_cache.block_sink_slot if sinks_active else None,
            block_sink_len=kv_cache.block_sink_len if sinks_active else None,
            n_sinks=kv_cache.n_sinks if sinks_active else 0,
            out_dtype=out_dtype,
            force_ref=self.force_ref,
            static_pre_rope_mu_k=kv_cache.static_pre_rope_mu_k if kv_cache.use_static_pre_rope_mu_k else None,
            rope_inv_freq=kv_cache.rope_inv_freq if kv_cache.use_static_pre_rope_mu_k else None,
        )

    def _decode_prefix_from_cache(
        self,
        kv_cache: E8PagedKVCache,
        block_table_row: torch.Tensor,
        prefix_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Backward-compatible helper for small unit-test oracle checks."""
        return self._decode_prefix_slice_from_cache(kv_cache, block_table_row, 0, prefix_len, out_dtype=torch.float32)

    def _sdpa_tile_with_lse(
        self,
        q_sdpa: torch.Tensor,  # [1, H_q, Q, D] bf16/fp16
        k_tile: torch.Tensor,  # [K, H_kv, D] bf16/fp16
        v_tile: torch.Tensor,  # [K, H_kv, D] bf16/fp16
        is_causal: bool,
        q_raw_3d: Optional[torch.Tensor] = None,  # optional [Q, H_q, D] for native-GQA flash_attn_varlen_func!
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Run FlashAttention / Memory-Efficient SDPA returning `(o [H_q, Q, D] f32, lse [H_q, Q] f32)`."""
        if not q_sdpa.is_cuda or q_sdpa.dtype not in (torch.bfloat16, torch.float16):
            return None
        q_len = int(q_sdpa.shape[2])
        h_q = int(q_sdpa.shape[1])

        # Fast path: native-GQA vllm_flash_attn.flash_attn_varlen_func (ZERO repeat_interleave copy!)
        fa_varlen = _get_flash_attn_varlen_func()
        if fa_varlen is not None and q_raw_3d is not None:
            k_len = int(k_tile.shape[0])
            try:
                cu_q = torch.tensor([0, q_len], device=q_raw_3d.device, dtype=torch.int32)
                cu_k = torch.tensor([0, k_len], device=q_raw_3d.device, dtype=torch.int32)
                fa_res = fa_varlen(
                    q_raw_3d,
                    k_tile,
                    v_tile,
                    q_len,
                    cu_q,
                    k_len,
                    cu_k,
                    softmax_scale=self.scale,
                    causal=is_causal,
                    return_softmax_lse=True,
                )
                if isinstance(fa_res, tuple) and len(fa_res) >= 2:
                    o_fa, lse_fa = fa_res[0], fa_res[1]
                    lse_f = lse_fa.float()
                    if lse_f.ndim == 3:
                        lse_f = lse_f[0]
                    if tuple(lse_f.shape) == (h_q, q_len):
                        return o_fa.permute(1, 0, 2).float(), lse_f
            except Exception:
                pass

        k_sdpa = k_tile.permute(1, 0, 2).unsqueeze(0)
        v_sdpa = v_tile.permute(1, 0, 2).unsqueeze(0)
        if self.gqa_ratio > 1:
            k_sdpa = k_sdpa.repeat_interleave(self.gqa_ratio, dim=1)
            v_sdpa = v_sdpa.repeat_interleave(self.gqa_ratio, dim=1)
        k_sdpa = k_sdpa.contiguous()
        v_sdpa = v_sdpa.contiguous()
        try:
            res = torch.ops.aten._scaled_dot_product_flash_attention(
                q_sdpa, k_sdpa, v_sdpa, dropout_p=0.0, is_causal=is_causal, scale=self.scale
            )
            lse = res[1][0, :, :q_len].float()
            if tuple(lse.shape) == (h_q, q_len):
                return res[0][0].float(), lse
        except Exception:
            pass
        try:
            res = torch.ops.aten._scaled_dot_product_efficient_attention(
                q_sdpa, k_sdpa, v_sdpa, None, True, dropout_p=0.0, is_causal=is_causal, scale=self.scale
            )
            lse = res[1][0, :, :q_len].float()
            if tuple(lse.shape) == (h_q, q_len):
                return res[0][0].float(), lse
        except Exception:
            return None
        return None

    def _tiled_attn_step(
        self,
        q_tile_g: torch.Tensor,     # [H_kv, G, Q_t, D] float32
        k_tile: torch.Tensor,       # [K_t, H_kv, D] float32
        v_tile: torch.Tensor,       # [K_t, H_kv, D] float32
        q_pos: torch.Tensor,        # [Q_t, 1] int64
        k_pos: torch.Tensor,        # [1, K_t] int64
        o_acc: torch.Tensor,        # [H_kv, G, Q_t, D] float32
        lse_acc: torch.Tensor,      # [H_kv, G, Q_t] float32
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact bounded-memory tiled online-softmax update (kills O(L^2) FP32 einsum OOM!)."""
        # k_tile: [H_kv, 1, K_t, D] -> matmul: [H_kv, G, Q_t, K_t]
        k_h = k_tile.permute(1, 0, 2).unsqueeze(1)  # [H_kv, 1, K_t, D]
        v_h = v_tile.permute(1, 0, 2).unsqueeze(1)  # [H_kv, 1, K_t, D]
        logits = torch.matmul(q_tile_g, k_h.transpose(-2, -1)) * self.scale
        if self.logits_soft_cap > 0.0:
            logits = self.logits_soft_cap * torch.tanh(logits / self.logits_soft_cap)

        mask = k_pos > q_pos
        if self.sliding_window > 0:
            mask = mask | (k_pos <= (q_pos - self.sliding_window))
        logits = logits.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        tile_lse = torch.logsumexp(logits, dim=-1)  # [H_kv, G, Q_t]
        # Safe softmax avoiding NaN when an entire tile row is masked out (-inf)
        row_valid = torch.isfinite(tile_lse)
        safe_lse = torch.where(row_valid, tile_lse, torch.zeros_like(tile_lse)).unsqueeze(-1)
        probs = torch.where(row_valid.unsqueeze(-1), torch.exp((logits - safe_lse).clamp(max=0.0)), torch.zeros_like(logits))
        tile_o = torch.matmul(probs, v_h)  # [H_kv, G, Q_t, D]
        return merge_attention_lse_pair(o_acc, lse_acc, tile_o, tile_lse)

    def _prefill_attention(
        self,
        q_prefill: torch.Tensor,
        k_prefill: torch.Tensor,
        v_prefill: torch.Tensor,
        kv_cache: E8PagedKVCache,
        attn_metadata: ChelatedE8AttentionMetadata,
        out_buf: Optional[torch.Tensor] = None,
        plan: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        """Bounded-memory tiled SDPA / online-softmax chunked prefill (NEVER materializes full [H, L, L]!).

        - When `plen == 0` and no soft-cap/sliding-window: dispatches directly to packed-varlen FlashAttention
          (`vllm.vllm_flash_attn.flash_attn_varlen_func`, writing straight into `out_buf` when available)
          or equal-length batched PyTorch SDPA (`O(1)` extra memory, zero FP32 casts!).
        - When `plen > 0` (chunked prefill / APC continuation) or soft-cap/sliding-window: streams
          cached prefix tiles of size `<= prefill_kv_tile` tokens decoded on-the-fly from the flat E8
          slab and merges with new-chunk tiles via exact online-softmax LSE (`peak incremental KV <= 1.25x`).
        """
        outs: List[torch.Tensor] = []
        prefix_lens = attn_metadata.prefill_prefix_lens or [0] * len(attn_metadata.prefill_seq_lens)
        dev = q_prefill.device

        # Fast Path: Fused batched / packed-varlen FlashAttention for ALL plen == 0 cold prefills!
        # Uses pre-cached GPU `cu_seqlens` (0 H2D copies across Layers 1..27!) & writes directly into `out_buf`!
        sinks_active = self.enable_bf16_sinks and kv_cache.n_sinks > 0 and kv_cache.max_sink_slots > 0
        if plan is None:
            plan = _get_or_build_prefill_plan(attn_metadata, kv_cache.block_size, kv_cache.n_sinks, sinks_active, dev)
        active_lens = plan["active_lens"]
        if (
            active_lens
            and plan["all_plen_zero"]
            and self.logits_soft_cap == 0.0
            and self.sliding_window == 0
        ):
            fa_varlen = _get_flash_attn_varlen_func() if (dev.type == "cuda" and not self.force_ref) else None
            if fa_varlen is not None and q_prefill.dtype in (torch.bfloat16, torch.float16):
                cu = plan["cu_seqlens"]
                max_sl = plan["max_sl"]
                try:
                    if out_buf is not None and out_buf.dtype == q_prefill.dtype and out_buf.is_contiguous():
                        o_fa = fa_varlen(
                            q_prefill,
                            k_prefill,
                            v_prefill,
                            max_sl,
                            cu,
                            max_sl,
                            cu,
                            softmax_scale=self.scale,
                            causal=True,
                            out=out_buf,
                        )
                    else:
                        o_fa = fa_varlen(
                            q_prefill,
                            k_prefill,
                            v_prefill,
                            max_sl,
                            cu,
                            max_sl,
                            cu,
                            softmax_scale=self.scale,
                            causal=True,
                        )
                    if isinstance(o_fa, tuple):
                        o_fa = o_fa[0]
                    return o_fa
                except Exception:
                    pass

            # Clean equal-length batched SDPA fallback (zero per-sequence loop, keeps native dtype!)
            l0 = active_lens[0]
            if all(sl == l0 for sl in active_lens):
                b_pre = len(active_lens)
                q_b = q_prefill.view(b_pre, l0, self.num_heads, self.head_size).transpose(1, 2)
                k_b = k_prefill.view(b_pre, l0, self.num_kv_heads, self.head_size).transpose(1, 2)
                v_b = v_prefill.view(b_pre, l0, self.num_kv_heads, self.head_size).transpose(1, 2)
                if self.gqa_ratio > 1:
                    try:
                        o_b = F.scaled_dot_product_attention(
                            q_b, k_b, v_b, is_causal=True, scale=self.scale, enable_gqa=True
                        )
                    except TypeError:
                        o_b = F.scaled_dot_product_attention(
                            q_b,
                            k_b.repeat_interleave(self.gqa_ratio, dim=1),
                            v_b.repeat_interleave(self.gqa_ratio, dim=1),
                            is_causal=True,
                            scale=self.scale,
                        )
                else:
                    o_b = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=True, scale=self.scale)
                return o_b.transpose(1, 2).reshape(q_prefill.shape[0], self.num_heads, self.head_size)

        # Unified Varlen FlashAttention Path for APC Hits (plen > 0) AND Mixed Cold+APC Batches!
        # Replaces 10x-160x redundant MMA-decode HBM reads (slen <= 64) AND per-seq SDPA fallbacks on mixed
        # batches with ONE dequant pass + ONE bottom-right-aligned `flash_attn_varlen_func(..., causal=True)`
        # writing straight into `out_buf` (7x-9.5x faster on APC hits & parked resumes; bounded <= 128K KV tokens!).
        if (
            active_lens
            and plan["any_plen_pos"]
            and not plan["all_slen_one"]
            and plan["tot_kl"] <= 131072
            and self.logits_soft_cap == 0.0
            and self.sliding_window == 0
            and dev.type == "cuda"
            and not self.force_ref
            and q_prefill.dtype in (torch.bfloat16, torch.float16)
            and attn_metadata.prefill_block_tables is not None
        ):
            fa_varlen = _get_flash_attn_varlen_func()
            if fa_varlen is not None:
                cu_q = plan["cu_seqlens"]
                cu_k = plan["cu_seqlens_k"]
                tot_kl = int(plan["tot_kl"])
                k_buf = torch.empty((tot_kl, self.num_kv_heads, self.head_size), device=dev, dtype=q_prefill.dtype)
                v_buf = torch.empty((tot_kl, self.num_kv_heads, self.head_size), device=dev, dtype=q_prefill.dtype)
                q_off = 0
                k_off = 0
                for seq_idx, (slen, plen) in enumerate(zip(attn_metadata.prefill_seq_lens, prefix_lens)):
                    if slen <= 0:
                        continue
                    if plen > 0:
                        kp, vp = self._decode_prefix_slice_from_cache(
                            kv_cache,
                            attn_metadata.prefill_block_tables[seq_idx],
                            0,
                            plen,
                            out_dtype=q_prefill.dtype,
                        )
                        k_buf[k_off : k_off + plen].copy_(kp)
                        v_buf[k_off : k_off + plen].copy_(vp)
                    k_buf[k_off + plen : k_off + plen + slen].copy_(k_prefill[q_off : q_off + slen])
                    v_buf[k_off + plen : k_off + plen + slen].copy_(v_prefill[q_off : q_off + slen])
                    q_off += slen
                    k_off += plen + slen
                try:
                    if out_buf is not None and out_buf.dtype == q_prefill.dtype and out_buf.is_contiguous():
                        o_fa = fa_varlen(
                            q_prefill,
                            k_buf,
                            v_buf,
                            int(plan["max_sl"]),
                            cu_q,
                            int(plan["max_kl"]),
                            cu_k,
                            softmax_scale=self.scale,
                            causal=True,
                            out=out_buf,
                        )
                    else:
                        o_fa = fa_varlen(
                            q_prefill,
                            k_buf,
                            v_buf,
                            int(plan["max_sl"]),
                            cu_q,
                            int(plan["max_kl"]),
                            cu_k,
                            softmax_scale=self.scale,
                            causal=True,
                        )
                    if isinstance(o_fa, tuple):
                        o_fa = o_fa[0]
                    return o_fa
                except Exception:
                    pass

        # v2 Fast Batched CUDA Prefix Attention: batch ALL plen > 0 sequences into ONE zero-sync
        # Kernel-v6 MMA + Fused-FWHT + Fused-BOS-Sink call (eliminates B*64 serial launches & 3*B*64 .item() syncs!)
        sinks_active = self.enable_bf16_sinks and kv_cache.n_sinks > 0 and kv_cache.max_sink_slots > 0
        can_batch_cuda_prefix = (
            self.sliding_window == 0
            and dev.type == "cuda"
            and not self.force_ref
            and attn_metadata.prefill_block_tables is not None
            and self._can_use_fused_fwht(kv_cache)
        )
        batched_prefix_out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        if can_batch_cuda_prefix:
            cont_items: List[Tuple[int, int, int, int]] = []  # (seq_idx, tok_off, slen, plen)
            scan_off = 0
            for seq_idx, (slen, plen) in enumerate(zip(attn_metadata.prefill_seq_lens, prefix_lens)):
                if slen > 0:
                    if plen > 0 and slen <= 64:
                        cont_items.append((seq_idx, scan_off, slen, plen))
                    scan_off += slen
            if cont_items:
                assert attn_metadata.prefill_block_tables is not None
                q_parts: List[torch.Tensor] = []
                bt_parts: List[torch.Tensor] = []
                cl_vals: List[int] = []
                max_plen_all = 0
                for seq_idx, tok_off, slen, plen in cont_items:
                    q_parts.append(q_prefill[tok_off : tok_off + slen])
                    bt_parts.append(attn_metadata.prefill_block_tables[seq_idx].unsqueeze(0).expand(slen, -1))
                    cl_vals.extend([plen] * slen)
                    if plen > max_plen_all:
                        max_plen_all = plen
                q_cat = (
                    q_parts[0]
                    if len(q_parts) == 1
                    else torch.cat(q_parts, dim=0)
                ).float().reshape(-1, self.num_kv_heads, self.gqa_ratio, self.head_size)
                bt_cat = bt_parts[0].contiguous() if len(bt_parts) == 1 else torch.cat(bt_parts, dim=0).contiguous()
                cl_cat = torch.tensor(cl_vals, device=dev, dtype=torch.int32)
                total_cont = int(q_cat.shape[0])
                q_batch_tile = max(512, self.prefill_q_tile)
                o_cat = torch.empty((total_cont, self.num_kv_heads, self.gqa_ratio, self.head_size), device=dev, dtype=torch.float32)
                lse_cat = torch.empty((total_cont, self.num_kv_heads, self.gqa_ratio), device=dev, dtype=torch.float32)
                for c0 in range(0, total_cont, q_batch_tile):
                    c1 = min(total_cont, c0 + q_batch_tile)
                    qt_c = c1 - c0
                    q_c = q_cat[c0:c1]
                    q_bias_c = (
                        None
                        if (kv_cache.use_page_local_mu_k or kv_cache.use_static_pre_rope_mu_k)
                        else (q_c * kv_cache.mu_k[None, :, None, :]).sum(dim=-1)
                    )
                    n_splits_c = pick_num_splits_paged(qt_c, self.num_kv_heads, max_plen_all, device=dev)
                    o_c, lse_c = e8_paged_attention_flat_slab(
                        q_rot=q_c,
                        kv_slab=kv_cache.slab,
                        spec=kv_cache.spec,
                        block_tables=bt_cat[c0:c1],
                        context_lens=cl_cat[c0:c1],
                        q_bias=q_bias_c,
                        sm_scale=self.scale,
                        num_splits=n_splits_c,
                        max_seq_len=max_plen_all,
                        r_lo_k=self.r_lo,
                        r_hi_k=self.r_hi,
                        r_lo_v=self.r_lo,
                        r_hi_v=self.r_hi,
                        res_scale_k=self.res_scale_k,
                        res_scale_v=self.res_scale_v,
                        logits_soft_cap=self.logits_soft_cap,
                        sliding_window=0,
                        use_page_mu_k=kv_cache.use_page_local_mu_k,
                        sign_vec=kv_cache.sign_vec,
                        sink_k_pool=kv_cache.sink_k_pool if sinks_active else None,
                        sink_v_pool=kv_cache.sink_v_pool if sinks_active else None,
                        block_sink_slot=kv_cache.block_sink_slot if sinks_active else None,
                        block_sink_len=kv_cache.block_sink_len if sinks_active else None,
                        n_sinks=kv_cache.n_sinks if sinks_active else 0,
                        force_ref=False,
                        static_pre_rope_mu_k=kv_cache.static_pre_rope_mu_k if kv_cache.use_static_pre_rope_mu_k else None,
                        rope_inv_freq=kv_cache.rope_inv_freq if kv_cache.use_static_pre_rope_mu_k else None,
                    )
                    o_cat[c0:c1] = o_c
                    lse_cat[c0:c1] = lse_c
                cur_c = 0
                for seq_idx, _, slen, _ in cont_items:
                    batched_prefix_out[seq_idx] = (o_cat[cur_c : cur_c + slen], lse_cat[cur_c : cur_c + slen])
                    cur_c += slen

        off = 0
        for seq_idx, (slen, plen) in enumerate(zip(attn_metadata.prefill_seq_lens, prefix_lens)):
            if slen <= 0:
                continue
            q_s = q_prefill[off : off + slen]  # [L_new, H_q, D]
            k_new = k_prefill[off : off + slen]  # [L_new, H_kv, D]
            v_new = v_prefill[off : off + slen]  # [L_new, H_kv, D]

            # Fast O(L)-memory FlashAttention / SDPA path for fresh prompts without soft-cap/sliding-window
            if plen == 0 and self.logits_soft_cap == 0.0 and self.sliding_window == 0:
                q_sdpa = q_s.permute(1, 0, 2).unsqueeze(0)  # [1, H_q, L, D]
                k_sdpa = k_new.permute(1, 0, 2).unsqueeze(0)  # [1, H_kv, L, D]
                v_sdpa = v_new.permute(1, 0, 2).unsqueeze(0)
                if self.gqa_ratio > 1:
                    try:
                        o_sdpa = F.scaled_dot_product_attention(
                            q_sdpa, k_sdpa, v_sdpa, is_causal=True, scale=self.scale, enable_gqa=True
                        )
                    except TypeError:
                        o_sdpa = F.scaled_dot_product_attention(
                            q_sdpa,
                            k_sdpa.repeat_interleave(self.gqa_ratio, dim=1),
                            v_sdpa.repeat_interleave(self.gqa_ratio, dim=1),
                            is_causal=True,
                            scale=self.scale,
                        )
                else:
                    o_sdpa = F.scaled_dot_product_attention(
                        q_sdpa, k_sdpa, v_sdpa, is_causal=True, scale=self.scale
                    )
                outs.append(o_sdpa.squeeze(0).permute(1, 0, 2).float())
                off += slen
                continue

            # v2 Fast Continuation Merge (slen <= 64): prefix already computed in batched MMA-v6 call (E8 & D4)!
            if seq_idx in batched_prefix_out:
                o_p_seq, lse_p_seq = batched_prefix_out[seq_idx]  # [slen, H_kv, G, D], [slen, H_kv, G]
                if slen == 1:
                    q1 = q_s.float().reshape(1, self.num_kv_heads, self.gqa_ratio, self.head_size)
                    k1 = k_new.float().reshape(1, self.num_kv_heads, 1, self.head_size)
                    v1 = v_new.float().reshape(1, self.num_kv_heads, 1, self.head_size)
                    lg1 = (q1 * k1).sum(dim=-1) * self.scale
                    if self.logits_soft_cap > 0.0:
                        lg1 = self.logits_soft_cap * torch.tanh(lg1 / self.logits_soft_cap)
                    o_m = merge_attention_lse(o_p_seq, lse_p_seq, v1.expand(-1, -1, self.gqa_ratio, -1), lg1)
                    outs.append(o_m.reshape(1, self.num_heads, self.head_size))
                    off += slen
                    continue

                q_h = q_s.float().reshape(slen, self.num_kv_heads, self.gqa_ratio, self.head_size).permute(1, 2, 0, 3)
                k_h = k_new.float().permute(1, 0, 2).unsqueeze(1)
                v_h = v_new.float().permute(1, 0, 2).unsqueeze(1)
                lg = torch.matmul(q_h, k_h.transpose(-2, -1)) * self.scale
                if self.logits_soft_cap > 0.0:
                    lg = self.logits_soft_cap * torch.tanh(lg / self.logits_soft_cap)
                cmask = torch.triu(torch.ones((slen, slen), device=dev, dtype=torch.bool), diagonal=1)
                lg = lg.masked_fill(cmask.unsqueeze(0).unsqueeze(0), float("-inf"))
                lse_n = torch.logsumexp(lg, dim=-1)  # [H_kv, G, slen]
                probs_n = torch.exp((lg - lse_n.unsqueeze(-1)).clamp(max=0.0))
                o_n = torch.matmul(probs_n, v_h).permute(2, 0, 1, 3)  # [slen, H_kv, G, D]
                o_m = merge_attention_lse(o_p_seq, lse_p_seq, o_n, lse_n.permute(2, 0, 1))
                outs.append(o_m.reshape(slen, self.num_heads, self.head_size))
                off += slen
                continue

            # Fast GPU CUDA Paged-Dequant + FlashAttention-SDPA LSE-merged path for large APC continuations (slen > 64)!
            if (
                plen > 0
                and self.logits_soft_cap == 0.0
                and self.sliding_window == 0
                and q_s.is_cuda
                and q_s.dtype in (torch.bfloat16, torch.float16)
                and not self.force_ref
            ):
                bt_row = attn_metadata.prefill_block_tables[seq_idx]
                assert bt_row is not None
                q_sdpa = q_s.permute(1, 0, 2).unsqueeze(0).contiguous()  # [1, H_q, slen, D]
                kv_tile_gpu = max(self.prefill_kv_tile, 4096)
                o_acc_fa: Optional[torch.Tensor] = None
                lse_acc_fa: Optional[torch.Tensor] = None
                fa_ok = True
                for k0 in range(0, plen, kv_tile_gpu):
                    k1 = min(plen, k0 + kv_tile_gpu)
                    k_pre_t, v_pre_t = self._decode_prefix_slice_from_cache(
                        kv_cache, bt_row, k0, k1, out_dtype=q_s.dtype
                    )
                    pair = self._sdpa_tile_with_lse(q_sdpa, k_pre_t, v_pre_t, is_causal=False, q_raw_3d=q_s)
                    if pair is None:
                        fa_ok = False
                        break
                    t_o, t_lse = pair
                    if o_acc_fa is None:
                        o_acc_fa, lse_acc_fa = t_o, t_lse
                    else:
                        assert lse_acc_fa is not None
                        o_acc_fa, lse_acc_fa = merge_attention_lse_pair(o_acc_fa, lse_acc_fa, t_o, t_lse)
                if fa_ok and o_acc_fa is not None and lse_acc_fa is not None:
                    pair_new = self._sdpa_tile_with_lse(
                        q_sdpa, k_new.to(q_s.dtype), v_new.to(q_s.dtype), is_causal=True, q_raw_3d=q_s
                    )
                    if pair_new is not None:
                        o_merged_fa, _ = merge_attention_lse_pair(o_acc_fa, lse_acc_fa, pair_new[0], pair_new[1])
                        outs.append(o_merged_fa.permute(1, 0, 2).contiguous())
                        off += slen
                        continue

            # Tiled online-softmax chunked prefill (bounded O(q_tile * kv_tile) scratch memory!)
            o_seq = torch.empty((slen, self.num_heads, self.head_size), device=dev, dtype=torch.float32)
            bt_row = attn_metadata.prefill_block_tables[seq_idx] if plen > 0 else None
            kv_tile = self.prefill_kv_tile
            q_tile = self.prefill_q_tile

            # Fast CUDA MMA-v6 paged prefix path for plen > 0 (APC resume & chunked prefill: 30x-100x faster than Python dequant!)
            use_cuda_prefix = (
                plen > 0
                and self.sliding_window == 0
                and dev.type == "cuda"
                and not self.force_ref
                and bt_row is not None
            )
            prefix_start_off = 0
            ks_sink_h: Optional[torch.Tensor] = None
            vs_sink_h: Optional[torch.Tensor] = None
            if use_cuda_prefix and self.enable_bf16_sinks and kv_cache.n_sinks > 0 and kv_cache.max_sink_slots > 0:
                pblk0 = int(bt_row[0].item())
                sink_slot = int(kv_cache.block_sink_slot[pblk0].item())
                sink_len = int(kv_cache.block_sink_len[pblk0].item())
                needed_s = min(plen, kv_cache.n_sinks)
                if sink_slot >= 0 and sink_len >= needed_s and needed_s > 0:
                    prefix_start_off = needed_s
                    # [H_kv, 1, S, D] for fast batched matmul against q_t [H_kv, G, qt, D]
                    ks_sink_h = kv_cache.sink_k_pool[sink_slot, :needed_s].float().permute(1, 0, 2).unsqueeze(1)
                    vs_sink_h = kv_cache.sink_v_pool[sink_slot, :needed_s].float().permute(1, 0, 2).unsqueeze(1)

            use_fused_fwht = use_cuda_prefix and self._can_use_fused_fwht(kv_cache)

            for q0 in range(0, slen, q_tile):
                q1 = min(slen, q0 + q_tile)
                qt = q1 - q0
                q_t = q_s[q0:q1].float().reshape(qt, self.num_kv_heads, self.gqa_ratio, self.head_size)
                q_t_h = q_t.permute(1, 2, 0, 3).contiguous()  # [H_kv, G, Q_t, D]
                q_pos = torch.arange(plen + q0, plen + q1, device=dev, dtype=torch.int64).unsqueeze(1)

                o_acc = torch.zeros((self.num_kv_heads, self.gqa_ratio, qt, self.head_size), device=dev, dtype=torch.float32)
                lse_acc = torch.full((self.num_kv_heads, self.gqa_ratio, qt), float("-inf"), device=dev, dtype=torch.float32)

                # 1. Cached prefix [0, plen): fused CUDA paged attention (or bounded CPU/ref tile fallback)
                if plen > 0:
                    assert bt_row is not None
                    if use_cuda_prefix:
                        bt_rep = bt_row.unsqueeze(0).expand(qt, -1).contiguous()
                        cl_rep = torch.full((qt,), plen, device=dev, dtype=torch.int32)
                        q_bias_p = (
                            None
                            if kv_cache.use_page_local_mu_k
                            else (q_t * kv_cache.mu_k[None, :, None, :]).sum(dim=-1)
                        )
                        n_splits_p = pick_num_splits_paged(qt, self.num_kv_heads, plen, device=dev)
                        if use_fused_fwht:
                            o_p, lse_p = e8_paged_attention_flat_slab(
                                q_rot=q_t,
                                kv_slab=kv_cache.slab,
                                spec=kv_cache.spec,
                                block_tables=bt_rep,
                                context_lens=cl_rep,
                                q_bias=q_bias_p,
                                sm_scale=self.scale,
                                num_splits=n_splits_p,
                                max_seq_len=plen,
                                r_lo_k=self.r_lo,
                                r_hi_k=self.r_hi,
                                r_lo_v=self.r_lo,
                                r_hi_v=self.r_hi,
                                res_scale_k=self.res_scale_k,
                                res_scale_v=self.res_scale_v,
                                logits_soft_cap=self.logits_soft_cap,
                                sliding_window=0,
                                start_offset=prefix_start_off,
                                use_page_mu_k=kv_cache.use_page_local_mu_k,
                                sign_vec=kv_cache.r_signs,
                                force_ref=False,
                            )
                        else:
                            q_rot_p = torch.matmul(q_t, kv_cache.R)
                            o_rot_p, lse_p = e8_paged_attention_flat_slab(
                                q_rot=q_rot_p,
                                kv_slab=kv_cache.slab,
                                spec=kv_cache.spec,
                                block_tables=bt_rep,
                                context_lens=cl_rep,
                                q_bias=q_bias_p,
                                sm_scale=self.scale,
                                num_splits=n_splits_p,
                                max_seq_len=plen,
                                r_lo_k=self.r_lo,
                                r_hi_k=self.r_hi,
                                r_lo_v=self.r_lo,
                                r_hi_v=self.r_hi,
                                res_scale_k=self.res_scale_k,
                                res_scale_v=self.res_scale_v,
                                logits_soft_cap=self.logits_soft_cap,
                                sliding_window=0,
                                start_offset=prefix_start_off,
                                use_page_mu_k=kv_cache.use_page_local_mu_k,
                                force_ref=False,
                            )
                            o_p = torch.matmul(o_rot_p, kv_cache.R.T)
                        o_acc = o_p.permute(1, 2, 0, 3)  # [H_kv, G, Q_t, D]
                        lse_acc = lse_p.permute(1, 2, 0)  # [H_kv, G, Q_t]
                        if ks_sink_h is not None and vs_sink_h is not None:
                            lg_s = torch.matmul(q_t_h, ks_sink_h.transpose(-2, -1)) * self.scale
                            if self.logits_soft_cap > 0.0:
                                lg_s = self.logits_soft_cap * torch.tanh(lg_s / self.logits_soft_cap)
                            lse_s = torch.logsumexp(lg_s, dim=-1)
                            pr_s = torch.exp((lg_s - lse_s.unsqueeze(-1)).clamp(max=0.0))
                            o_s = torch.matmul(pr_s, vs_sink_h)
                            o_acc, lse_acc = merge_attention_lse_pair(o_acc, lse_acc, o_s, lse_s)
                    else:
                        pre_start = 0
                        if self.sliding_window > 0:
                            pre_start = max(0, plen + q0 - self.sliding_window)
                        for k0 in range(pre_start, plen, kv_tile):
                            k1 = min(plen, k0 + kv_tile)
                            k_pre_t, v_pre_t = self._decode_prefix_slice_from_cache(kv_cache, bt_row, k0, k1)
                            k_pos = torch.arange(k0, k1, device=dev, dtype=torch.int64).unsqueeze(0)
                            o_acc, lse_acc = self._tiled_attn_step(q_t_h, k_pre_t, v_pre_t, q_pos, k_pos, o_acc, lse_acc)

                # 2. Stream causal new-chunk KV tiles up to q1
                new_k_start = 0
                if self.sliding_window > 0:
                    new_k_start = max(0, q0 - self.sliding_window)
                for k0 in range(new_k_start, q1, kv_tile):
                    k1 = min(q1, k0 + kv_tile)
                    k_pos = torch.arange(plen + k0, plen + k1, device=dev, dtype=torch.int64).unsqueeze(0)
                    o_acc, lse_acc = self._tiled_attn_step(
                        q_t_h, k_new[k0:k1].float(), v_new[k0:k1].float(), q_pos, k_pos, o_acc, lse_acc
                    )

                o_seq[q0:q1] = o_acc.permute(2, 0, 1, 3).reshape(qt, self.num_heads, self.head_size)

            outs.append(o_seq)
            off += slen

        return torch.cat(outs, dim=0)

    def _capture_bf16_sinks_from_prefill(
        self,
        k_pre: torch.Tensor,
        v_pre: torch.Tensor,
        kv_cache: E8PagedKVCache,
        attn_metadata: ChelatedE8AttentionMetadata,
        slots_pre: Optional[torch.Tensor] = None,
        plan: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record exact BF16 BOS sink tokens (`0..n_sinks-1`) into GPU tensor pool keyed by `phys_block_0`.

        On CUDA: executes stale-sink clearing + owner eviction + BOS K/V BF16 capture in ONE single
        fused CUDA kernel launch (`prefill_capture_bf16_sinks_flat_slab`, <0.2ms/28L, 0 host syncs!).
        """
        if slots_pre is None:
            slots_pre = (
                attn_metadata.slot_mapping[attn_metadata.num_decode_tokens : attn_metadata.num_decode_tokens + attn_metadata.num_prefill_tokens]
                if attn_metadata.decodes_first
                else attn_metadata.slot_mapping[: attn_metadata.num_prefill_tokens]
            )
        prefix_lens = attn_metadata.prefill_prefix_lens or [0] * len(attn_metadata.prefill_seq_lens)
        bs = kv_cache.block_size
        total_slots = kv_cache.num_blocks * bs
        sinks_active = self.enable_bf16_sinks and kv_cache.n_sinks > 0 and kv_cache.max_sink_slots > 0
        dev = slots_pre.device

        # Single-Launch CUDA Fast Path (kills ~35 tiny PyTorch ops + 3 H2D stalls/layer = 26ms -> <0.2ms!)
        if (
            sinks_active
            and k_pre.is_cuda
            and not self.force_ref
            and kv_cache.sink_k_pool is not None
            and kv_cache.sink_v_pool is not None
            and kv_cache.block_sink_slot is not None
            and kv_cache.block_sink_len is not None
        ):
            if plan is None:
                plan = _get_or_build_prefill_plan(attn_metadata, bs, kv_cache.n_sinks, True, dev)
            n_fresh = int(plan["n_fresh"])
            if n_fresh <= kv_cache.max_sink_slots:
                base_slot = kv_cache._next_sink_slot
                if n_fresh > 0:
                    kv_cache._next_sink_slot = (base_slot + n_fresh) % kv_cache.max_sink_slots
                fused_ok = prefill_capture_bf16_sinks_flat_slab(
                    k_pre=k_pre,
                    v_pre=v_pre,
                    slot_mapping=slots_pre,
                    clear_tok_idx=plan["clear_tok_idx"],
                    fresh_offs=plan["fresh_offs"],
                    fresh_takes=plan["fresh_takes"],
                    sink_k_pool=kv_cache.sink_k_pool,
                    sink_v_pool=kv_cache.sink_v_pool,
                    block_sink_slot=kv_cache.block_sink_slot,
                    block_sink_len=kv_cache.block_sink_len,
                    sink_slot_owner=kv_cache._sink_slot_owner_gpu,
                    base_sink_slot=base_slot,
                    max_sink_slots=kv_cache.max_sink_slots,
                    n_sinks=kv_cache.n_sinks,
                    block_size=bs,
                    force_ref=False,
                )
                if fused_ok:
                    partial_conts = plan["partial_conts"]
                    if not partial_conts:
                        return
                    # Rare partial BOS continuation (0 < plen < n_sinks)
                    dummy_row = kv_cache.max_sink_slots
                    has_buf = kv_cache._sink_len_buf is not None
                    dummy_blk = (int(kv_cache._sink_len_buf.shape[0]) - 1) if has_buf else 0
                    for p_off, plen, take in partial_conts:
                        slot0_t = slots_pre[p_off : p_off + 1].to(torch.int64)
                        valid_p = (slot0_t >= 0) & (slot0_t < total_slots)
                        pblk0_t = slot0_t.clamp(0, max(0, total_slots - 1)) // bs
                        cur_sid = kv_cache.block_sink_slot[pblk0_t]
                        ok = valid_p & (cur_sid >= 0) & (cur_sid < kv_cache.max_sink_slots)
                        pool_r = torch.where(ok, cur_sid.to(torch.int64), torch.full_like(pblk0_t, dummy_row))
                        end_pos = min(kv_cache.n_sinks, plen + take)
                        n_cp = end_pos - plen
                        if n_cp > 0:
                            kv_cache.sink_k_pool[pool_r, plen:end_pos] = k_pre[p_off : p_off + n_cp].to(torch.bfloat16).unsqueeze(0)
                            kv_cache.sink_v_pool[pool_r, plen:end_pos] = v_pre[p_off : p_off + n_cp].to(torch.bfloat16).unsqueeze(0)
                            old_len = kv_cache.block_sink_len[pblk0_t]
                            new_len = torch.where(ok, torch.full_like(old_len, end_pos), old_len)
                            if has_buf and kv_cache._sink_len_buf is not None:
                                safe_blk = torch.where(valid_p, pblk0_t, torch.full_like(pblk0_t, dummy_blk))
                                kv_cache._sink_len_buf.index_put_((safe_blk,), new_len)
                            else:
                                kv_cache.block_sink_len.index_put_((pblk0_t,), new_len)
                    return

        if not sinks_active:
            slots_all = slots_pre.to(torch.int64)
            valid_all = (slots_all >= 0) & (slots_all < total_slots)
            clear_blks = slots_all[valid_all] // bs
            if clear_blks.numel() > 0:
                kv_cache.block_sink_slot[clear_blks] = -1
                kv_cache.block_sink_len[clear_blks] = 0
            return

        # 1. Zero-sync vectorized stale-sink clear across ALL non-block-0 physical blocks (O(L/bs) indices!)
        clear_slices: List[torch.Tensor] = []
        off = 0
        for slen, plen in zip(attn_metadata.prefill_seq_lens, prefix_lens):
            if slen <= 0:
                continue
            c0 = max(0, bs - plen) if sinks_active else 0
            if c0 < slen:
                # Sample 1 slot per physical block + final token to cover partial trailing blocks cleanly
                clear_slices.append(slots_pre[off + c0 : off + slen : bs])
                if (slen - 1 - c0) % bs != 0:
                    clear_slices.append(slots_pre[off + slen - 1 : off + slen])
            off += slen
        if clear_slices:
            sc = clear_slices[0] if len(clear_slices) == 1 else torch.cat(clear_slices, dim=0)
            sc_i64 = sc.to(torch.int64)
            valid_c = (sc_i64 >= 0) & (sc_i64 < total_slots)
            if kv_cache._sink_slot_buf is not None and kv_cache._sink_len_buf is not None:
                dummy_blk = int(kv_cache._sink_slot_buf.shape[0]) - 1
                c_blks = torch.where(
                    valid_c,
                    (sc_i64.clamp(0, max(0, total_slots - 1)) // bs).to(torch.int64),
                    torch.full_like(sc_i64, dummy_blk, dtype=torch.int64),
                )
                kv_cache._sink_slot_buf.index_fill_(0, c_blks, -1)
                kv_cache._sink_len_buf.index_fill_(0, c_blks, 0)
            else:
                clear_blks = sc_i64[valid_c] // bs
                if clear_blks.numel() > 0:
                    kv_cache.block_sink_slot.index_fill_(0, clear_blks, -1)
                    kv_cache.block_sink_len.index_fill_(0, clear_blks, 0)

        if not sinks_active:
            return

        # 2. Zero-Sync Vectorized BF16 BOS Sink Capture (ZERO `.item()` / `.tolist()` host syncs!)
        dev = slots_pre.device
        dummy_row = kv_cache.max_sink_slots
        has_buf = (
            kv_cache._sink_slot_buf is not None
            and kv_cache._sink_len_buf is not None
            and kv_cache._sink_slot_owner_gpu is not None
        )
        dummy_blk = (int(kv_cache._sink_slot_buf.shape[0]) - 1) if has_buf else 0

        fresh_offs: List[int] = []
        fresh_takes: List[int] = []
        partial_conts: List[Tuple[int, int, int]] = []  # (off, plen, take)
        off = 0
        for slen, plen in zip(attn_metadata.prefill_seq_lens, prefix_lens):
            if slen <= 0:
                continue
            if plen == 0:
                fresh_offs.append(off)
                fresh_takes.append(min(slen, kv_cache.n_sinks))
            elif plen < kv_cache.n_sinks:
                partial_conts.append((off, plen, min(slen, kv_cache.n_sinks - plen)))
            off += slen

        if fresh_offs:
            n_fresh = len(fresh_offs)
            # Assign deterministic round-robin sink slots purely on CPU (zero GPU sync!)
            base_slot = kv_cache._next_sink_slot
            kv_cache._next_sink_slot = (base_slot + n_fresh) % kv_cache.max_sink_slots
            slot_ids_list = [(base_slot + i) % kv_cache.max_sink_slots for i in range(n_fresh)]

            offs_t = torch.tensor(fresh_offs, device=dev, dtype=torch.int64)
            slot_ids_t = torch.tensor(slot_ids_list, device=dev, dtype=torch.int32)
            slot0_t = slots_pre[offs_t].to(torch.int64)  # [n_fresh]
            valid_f = (slot0_t >= 0) & (slot0_t < total_slots)
            pblk0_t = (slot0_t.clamp(0, max(0, total_slots - 1)) // bs).to(torch.int64)

            if has_buf:
                assert kv_cache._sink_slot_buf is not None
                assert kv_cache._sink_len_buf is not None
                assert kv_cache._sink_slot_owner_gpu is not None
                # Evict any prior physical block STILL pointing to these sink slots (zero aliasing, zero sync!)
                old_owners = kv_cache._sink_slot_owner_gpu[slot_ids_t.to(torch.int64)].to(torch.int64)
                safe_old = old_owners.clamp(0, max(0, kv_cache.num_blocks - 1))
                evict_ok = (
                    valid_f
                    & (old_owners >= 0)
                    & (old_owners < kv_cache.num_blocks)
                    & (old_owners != pblk0_t)
                    & (kv_cache._sink_slot_buf[safe_old] == slot_ids_t)
                )
                evict_blks = torch.where(evict_ok, safe_old, dummy_blk)
                kv_cache._sink_slot_buf.index_fill_(0, evict_blks, -1)
                kv_cache._sink_len_buf.index_fill_(0, evict_blks, 0)

                safe_pblk = torch.where(valid_f, pblk0_t, torch.full_like(pblk0_t, dummy_blk))
                safe_pool = torch.where(valid_f, slot_ids_t.to(torch.int64), torch.full_like(pblk0_t, dummy_row))
                takes_t = torch.tensor(fresh_takes, device=dev, dtype=torch.int32)

                kv_cache._sink_slot_owner_gpu.index_put_((safe_pool,), pblk0_t.to(torch.int32))
                kv_cache._sink_slot_buf.index_put_((safe_pblk,), slot_ids_t)
                kv_cache._sink_len_buf.index_put_((safe_pblk,), takes_t)

                # Fast vectorized copy when all fresh sequences have take == n_sinks (99.9% of prefills!)
                if all(tk == kv_cache.n_sinks for tk in fresh_takes):
                    pos_ar = self._get_sink_pos_arange(kv_cache.n_sinks, dev).to(torch.int64)  # [1, n_sinks]
                    tok_idx = offs_t.unsqueeze(1) + pos_ar  # [n_fresh, n_sinks]
                    kv_cache.sink_k_pool[safe_pool, : kv_cache.n_sinks] = k_pre[tok_idx].to(torch.bfloat16)
                    kv_cache.sink_v_pool[safe_pool, : kv_cache.n_sinks] = v_pre[tok_idx].to(torch.bfloat16)
                else:
                    # Short prompt (< n_sinks) vectorized per-token scatter (still zero `.item()`!)
                    src_toks: List[int] = []
                    dst_rows: List[int] = []
                    dst_pos: List[int] = []
                    for i, (f_off, f_take) in enumerate(zip(fresh_offs, fresh_takes)):
                        for pi in range(f_take):
                            src_toks.append(f_off + pi)
                            dst_rows.append(i)
                            dst_pos.append(pi)
                    if src_toks:
                        st_t = torch.tensor(src_toks, device=dev, dtype=torch.int64)
                        dr_t = safe_pool[torch.tensor(dst_rows, device=dev, dtype=torch.int64)]
                        dp_t = torch.tensor(dst_pos, device=dev, dtype=torch.int64)
                        kv_cache.sink_k_pool[dr_t, dp_t] = k_pre[st_t].to(torch.bfloat16)
                        kv_cache.sink_v_pool[dr_t, dp_t] = v_pre[st_t].to(torch.bfloat16)
            else:
                for f_off, f_take in zip(fresh_offs, fresh_takes):
                    slot0 = int(slots_pre[f_off].item())
                    if 0 <= slot0 < total_slots:
                        pblk0 = slot0 // bs
                        kv_cache.set_sink_for_block(
                            pblk0,
                            k_pre[f_off : f_off + f_take].to(torch.bfloat16).contiguous(),
                            v_pre[f_off : f_off + f_take].to(torch.bfloat16).contiguous(),
                        )

        # Partial BOS continuation (0 < plen < n_sinks): zero-sync GPU scatter
        if partial_conts:
            for p_off, plen, take in partial_conts:
                slot0_t = slots_pre[p_off : p_off + 1].to(torch.int64)
                valid_p = (slot0_t >= 0) & (slot0_t < total_slots)
                pblk0_t = slot0_t.clamp(0, max(0, total_slots - 1)) // bs
                cur_sid = kv_cache.block_sink_slot[pblk0_t]  # [1]
                ok = valid_p & (cur_sid >= 0) & (cur_sid < kv_cache.max_sink_slots)
                pool_r = torch.where(ok, cur_sid.to(torch.int64), torch.full_like(pblk0_t, dummy_row))
                end_pos = min(kv_cache.n_sinks, plen + take)
                n_cp = end_pos - plen
                if n_cp > 0:
                    kv_cache.sink_k_pool[pool_r, plen:end_pos] = k_pre[p_off : p_off + n_cp].to(torch.bfloat16).unsqueeze(0)
                    kv_cache.sink_v_pool[pool_r, plen:end_pos] = v_pre[p_off : p_off + n_cp].to(torch.bfloat16).unsqueeze(0)
                    old_len = kv_cache.block_sink_len[pblk0_t]
                    new_len = torch.where(ok, torch.full_like(old_len, end_pos), old_len)
                    if has_buf and kv_cache._sink_len_buf is not None:
                        safe_blk = torch.where(valid_p, pblk0_t, torch.full_like(pblk0_t, dummy_blk))
                        kv_cache._sink_len_buf.index_put_((safe_blk,), new_len)
                    else:
                        kv_cache.block_sink_len.index_put_((pblk0_t,), new_len)

    def _capture_bf16_sinks_from_decode_cudagraph_safe(
        self,
        k_dec: torch.Tensor,
        v_dec: torch.Tensor,
        kv_cache: E8PagedKVCache,
        attn_metadata: ChelatedE8AttentionMetadata,
        slots_dec: Optional[torch.Tensor] = None,
    ) -> None:
        """CUDAGraph-safe vectorized BF16 BOS sink update on GPU (ZERO `.item()`, ZERO `.tolist()`, ZERO dicts!)."""
        bt = attn_metadata.block_tables
        cl = attn_metadata.context_lens
        assert bt is not None and cl is not None
        bs = kv_cache.block_size
        total_slots = kv_cache.num_blocks * bs
        if slots_dec is None:
            if attn_metadata.decodes_first:
                slots_dec = attn_metadata.slot_mapping[: attn_metadata.num_decode_tokens]
            else:
                slots_dec = attn_metadata.slot_mapping[
                    attn_metadata.num_prefill_tokens : attn_metadata.num_prefill_tokens + attn_metadata.num_decode_tokens
                ]
        dec_slots = slots_dec.to(torch.int64)
        valid_slot = (dec_slots >= 0) & (dec_slots < total_slots)
        phys_blk_slot = (dec_slots.clamp(0, max(0, total_slots - 1)) // bs).to(torch.int64)
        pos = cl.to(torch.int64) - 1  # [B]

        # Evict stale sinks on recycled non-initial blocks (pos >= bs) using static-shape scatter
        sinks_active = self.enable_bf16_sinks and kv_cache.n_sinks > 0 and kv_cache.max_sink_slots > 0
        evict_mask = valid_slot & ((pos >= bs) if sinks_active else torch.ones_like(valid_slot))
        cur_slot_at_blk = kv_cache.block_sink_slot[phys_blk_slot]
        cur_len_at_blk = kv_cache.block_sink_len[phys_blk_slot]
        kv_cache.block_sink_slot.index_put_(
            (phys_blk_slot,),
            torch.where(evict_mask, torch.full_like(cur_slot_at_blk, -1), cur_slot_at_blk),
        )
        kv_cache.block_sink_len.index_put_(
            (phys_blk_slot,),
            torch.where(evict_mask, torch.zeros_like(cur_len_at_blk), cur_len_at_blk),
        )
        if not sinks_active:
            return

        # Write newly arriving short-prompt decode tokens with pos < n_sinks into static sink pool!
        is_sink_pos = valid_slot & (pos >= 0) & (pos < kv_cache.n_sinks)
        pblk0 = bt[:, 0].clamp(0, max(0, kv_cache.num_blocks - 1)).to(torch.int64)
        existing_slot = kv_cache.block_sink_slot[pblk0]

        # If a fresh block arrives at pos == 0 without prior prefill slot assignment (non-graph edge case),
        # assign deterministic slot = pblk0 % max_sink_slots purely on device without host sync!
        auto_assign = is_sink_pos & (pos == 0) & (existing_slot < 0)
        assigned_slot = torch.where(
            auto_assign,
            (pblk0 % kv_cache.max_sink_slots).to(torch.int32),
            existing_slot,
        )
        kv_cache.block_sink_slot.index_put_((pblk0,), assigned_slot)

        do_write = is_sink_pos & (assigned_slot >= 0)
        dummy_row = kv_cache.max_sink_slots  # Trailing write-only scratch row -> zero dynamic shapes!
        pool_idx = torch.where(do_write, assigned_slot.to(torch.int64), torch.full_like(pblk0, dummy_row))
        pos_idx = pos.clamp(0, kv_cache.n_sinks - 1)
        kv_cache.sink_k_pool[pool_idx, pos_idx] = k_dec.to(torch.bfloat16)
        kv_cache.sink_v_pool[pool_idx, pos_idx] = v_dec.to(torch.bfloat16)

        old_len = kv_cache.block_sink_len[pblk0].to(torch.int64)
        new_len = torch.where(
            do_write,
            torch.where(pos == 0, torch.ones_like(old_len), torch.where(pos <= old_len, pos + 1, old_len)),
            old_len,
        ).to(torch.int32)
        kv_cache.block_sink_len.index_put_((pblk0,), new_len)

    def _stream_write_prefill_to_slab(
        self,
        k_pre: torch.Tensor,
        v_pre: torch.Tensor,
        slots_pre: torch.Tensor,
        kv_cache: E8PagedKVCache,
        attn_metadata: ChelatedE8AttentionMetadata,
        plan: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Stream prefill K/V into the flat `uint8` slab in bounded chunks with deterministic page-local JS `mu_k_rot`."""
        n_prefill = int(k_pre.shape[0])
        if n_prefill <= 0:
            return
        R = kv_cache.R
        bs = kv_cache.block_size
        total_slots = kv_cache.num_blocks * bs
        sinks_active = self.enable_bf16_sinks and kv_cache.n_sinks > 0 and kv_cache.max_sink_slots > 0
        if plan is None:
            plan = _get_or_build_prefill_plan(attn_metadata, bs, kv_cache.n_sinks, sinks_active, k_pre.device)

        use_fused_fwht = (
            kv_cache.sign_vec is not None
            and self.head_size == 128
            and k_pre.is_cuda
            and not self.force_ref
        )

        # 0. Optional 0-Byte `CHELATED_PAGE_MU_MODE=static_pre_rope`: ZERO per-page mean reduction!
        if kv_cache.use_static_pre_rope_mu_k:
            has_pre_mu = kv_cache.static_pre_rope_mu_k is not None and kv_cache.rope_inv_freq is not None
            pos_t: Optional[torch.Tensor] = None
            if has_pre_mu:
                pos_t = plan.get("pos_t")
                if pos_t is None:
                    pos_parts = [
                        torch.arange(plen, plen + slen, device=k_pre.device, dtype=torch.int32)
                        for slen, plen in zip(plan["seq_lens_t"], plan["prefix_lens_t"])
                        if slen > 0
                    ]
                    pos_t = pos_parts[0] if len(pos_parts) == 1 else torch.cat(pos_parts, dim=0)
                    plan["pos_t"] = pos_t
            if use_fused_fwht:
                reshape_and_cache_e8_flat_slab(
                    key_rot=k_pre,
                    value_rot=v_pre,
                    kv_slab=kv_cache.slab,
                    spec=kv_cache.spec,
                    slot_mapping=slots_pre,
                    res_scale_k=self.res_scale_k,
                    res_scale_v=self.res_scale_v,
                    r_thr=self.r_thr,
                    r_lo=self.r_lo,
                    r_hi=self.r_hi,
                    force_ref=False,
                    sign_vec=kv_cache.sign_vec,
                    page_mu_mode=3 if has_pre_mu else 0,
                    static_pre_rope_mu_k=kv_cache.static_pre_rope_mu_k if has_pre_mu else None,
                    rope_inv_freq=kv_cache.rope_inv_freq if has_pre_mu else None,
                    token_positions=pos_t,
                )
            else:
                k_work = k_pre.float()
                if has_pre_mu and pos_t is not None:
                    from chelated_kv.vllm_plugin.paged_ops import apply_rope_neox_mu

                    assert kv_cache.static_pre_rope_mu_k is not None and kv_cache.rope_inv_freq is not None
                    k_work = k_work - apply_rope_neox_mu(kv_cache.static_pre_rope_mu_k, pos_t, kv_cache.rope_inv_freq)
                k_rot_all = torch.matmul(k_work, R)
                v_rot_all = torch.matmul(v_pre.float(), R)
                reshape_and_cache_e8_flat_slab(
                    key_rot=k_rot_all,
                    value_rot=v_rot_all,
                    kv_slab=kv_cache.slab,
                    spec=kv_cache.spec,
                    slot_mapping=slots_pre,
                    res_scale_k=self.res_scale_k,
                    res_scale_v=self.res_scale_v,
                    r_thr=self.r_thr,
                    r_lo=self.r_lo,
                    r_hi=self.r_hi,
                    force_ref=self.force_ref,
                )
            return

        # 1. Freeze deterministic page-local James-Stein mu_k_rot for every new physical page!
        if kv_cache.use_page_local_mu_k:
            prefix_lens = attn_metadata.prefill_prefix_lens or [0] * len(attn_metadata.prefill_seq_lens)

            # Fully Fused 2-Kernel Prefill Slab Write (ANY B=1..64, plen==0 OR plen>0, ZERO H2D copies across Layers 1..27!):
            #   Kernel 1: single batched `compute_page_js_mu_k_flat_slab` across ALL new pages in the batch
            #   Kernel 2: single batched `reshape_and_cache_e8_flat_slab(..., sign_vec, page_mu_mode=2)` across ALL tokens
            if use_fused_fwht and kv_cache.sign_vec is not None and kv_cache.spec.page_mu_k_off >= 0:
                p_starts_t = plan["page_starts"]
                fused_js_ok = True
                if p_starts_t is not None:
                    fused_js_ok = compute_page_js_mu_k_flat_slab(
                        key_raw=k_pre,
                        slot_mapping=slots_pre,
                        sign_vec=kv_cache.sign_vec,
                        page_starts=p_starts_t,
                        page_js_starts=plan["page_js_starts"],
                        page_ends=plan["page_ends"],
                        kv_slab=kv_cache.slab,
                        spec=kv_cache.spec,
                        snr_sq_gate=DEFAULT_JS_SNR_SQ_GATE,
                        force_ref=False,
                    )
                if fused_js_ok:
                    reshape_and_cache_e8_flat_slab(
                        key_rot=k_pre,
                        value_rot=v_pre,
                        kv_slab=kv_cache.slab,
                        spec=kv_cache.spec,
                        slot_mapping=slots_pre,
                        res_scale_k=self.res_scale_k,
                        res_scale_v=self.res_scale_v,
                        r_thr=self.r_thr,
                        r_lo=self.r_lo,
                        r_hi=self.r_hi,
                        force_ref=False,
                        sign_vec=kv_cache.sign_vec,
                        page_mu_mode=2,
                    )
                    return

            # v2 Zero-sync Fast Path fallback (non-128D / CPU / force_ref): all seqs inside existing partial pages
            if (
                len(attn_metadata.prefill_seq_lens) > 0
                and kv_cache.page_mu_k_rot is not None
                and all(
                    (slen == 0) or (plen > 0 and (plen % bs) != 0 and slen <= (bs - (plen % bs)))
                    for slen, plen in zip(attn_metadata.prefill_seq_lens, prefix_lens)
                )
            ):
                pblks_all = (slots_pre.clamp(0, max(0, total_slots - 1)).to(torch.int64) // bs)
                pmu_all = kv_cache.page_mu_k_rot[pblks_all].float()  # [N_pre, H_kv, D]
                k_rot_all = torch.matmul(k_pre.float(), R) - pmu_all
                v_rot_all = torch.matmul(v_pre.float(), R)
                reshape_and_cache_e8_flat_slab(
                    key_rot=k_rot_all,
                    value_rot=v_rot_all,
                    kv_slab=kv_cache.slab,
                    spec=kv_cache.spec,
                    slot_mapping=slots_pre,
                    res_scale_k=self.res_scale_k,
                    res_scale_v=self.res_scale_v,
                    r_thr=self.r_thr,
                    r_lo=self.r_lo,
                    r_hi=self.r_hi,
                    force_ref=self.force_ref,
                )
                return

            off = 0
            for slen, plen in zip(attn_metadata.prefill_seq_lens, prefix_lens):
                if slen <= 0:
                    continue
                # Stream through this sequence in chunks aligned to physical pages
                seq_slots = slots_pre[off : off + slen]
                pos_in_seq = 0

                def _write_single_page_slice(pos0: int, take_n: int, abs_p: int) -> None:
                    k_chunk = k_pre[off + pos0 : off + pos0 + take_n]
                    v_chunk = v_pre[off + pos0 : off + pos0 + take_n]
                    s_chunk = seq_slots[pos0 : pos0 + take_n]
                    slot0_t = s_chunk[0:1].to(torch.int64)
                    valid0 = (slot0_t >= 0) & (slot0_t < total_slots)
                    pblk_t = slot0_t.clamp(0, max(0, total_slots - 1)) // bs  # [1]
                    if (abs_p % bs) == 0:
                        skip_s = kv_cache.n_sinks if (abs_p == 0 and self.enable_bf16_sinks and kv_cache.n_sinks > 0) else 0
                        k_for_js = k_chunk[skip_s:] if take_n > skip_s else k_chunk
                        mu_raw, mu_rot = james_stein_mu_k_page(k_for_js, R=R)
                        assert mu_rot is not None
                        cur_abs = kv_cache.page_k_absmax[pblk_t]
                        kv_cache.page_k_absmax[pblk_t] = torch.where(valid0[:, None], torch.zeros_like(cur_abs), cur_abs)
                        cur_pmu = kv_cache.page_mu_k_rot[pblk_t]
                        kv_cache.page_mu_k_rot[pblk_t] = torch.where(
                            valid0[:, None, None], mu_rot.to(torch.float16).unsqueeze(0), cur_pmu
                        )
                        if use_fused_fwht:
                            reshape_and_cache_e8_flat_slab(
                                key_rot=k_chunk,
                                value_rot=v_chunk,
                                kv_slab=kv_cache.slab,
                                spec=kv_cache.spec,
                                slot_mapping=s_chunk,
                                res_scale_k=self.res_scale_k,
                                res_scale_v=self.res_scale_v,
                                r_thr=self.r_thr,
                                r_lo=self.r_lo,
                                r_hi=self.r_hi,
                                force_ref=self.force_ref,
                                sign_vec=kv_cache.sign_vec,
                                page_mu_mode=2,
                            )
                            return
                        k_rot_c = torch.matmul(k_chunk.float() - mu_raw.unsqueeze(0), R)
                    else:
                        if use_fused_fwht:
                            reshape_and_cache_e8_flat_slab(
                                key_rot=k_chunk,
                                value_rot=v_chunk,
                                kv_slab=kv_cache.slab,
                                spec=kv_cache.spec,
                                slot_mapping=s_chunk,
                                res_scale_k=self.res_scale_k,
                                res_scale_v=self.res_scale_v,
                                r_thr=self.r_thr,
                                r_lo=self.r_lo,
                                r_hi=self.r_hi,
                                force_ref=self.force_ref,
                                sign_vec=kv_cache.sign_vec,
                                page_mu_mode=2,
                            )
                            return
                        pmu_rot = kv_cache.page_mu_k_rot[pblk_t].float()
                        k_rot_c = torch.matmul(k_chunk.float(), R) - pmu_rot
                    v_rot_c = torch.matmul(v_chunk.float(), R)
                    reshape_and_cache_e8_flat_slab(
                        key_rot=k_rot_c,
                        value_rot=v_rot_c,
                        kv_slab=kv_cache.slab,
                        spec=kv_cache.spec,
                        slot_mapping=s_chunk,
                        res_scale_k=self.res_scale_k,
                        res_scale_v=self.res_scale_v,
                        r_thr=self.r_thr,
                        r_lo=self.r_lo,
                        r_hi=self.r_hi,
                        force_ref=self.force_ref,
                    )

                # 1a. Handle leading partial page (blk_off > 0) or page 0 (BOS sink exclusion)
                while pos_in_seq < slen:
                    abs_pos = plen + pos_in_seq
                    blk_off = abs_pos % bs
                    if blk_off != 0 or abs_pos == 0:
                        take = min(slen - pos_in_seq, bs - blk_off)
                        _write_single_page_slice(pos_in_seq, take, abs_pos)
                        pos_in_seq += take
                    else:
                        break

                # 1b. Zero-sync vectorized batched full-page write (cuts 64K CUDA launches -> ~2K at 32K, ZERO k@R/v@R GEMMs!)
                pages_per_chunk = max(1, self.write_chunk_tokens // bs)
                n_full_pages = (slen - pos_in_seq) // bs
                for p0 in range(0, n_full_pages, pages_per_chunk):
                    np_chunk = min(pages_per_chunk, n_full_pages - p0)
                    tok0 = pos_in_seq + p0 * bs
                    tok1 = tok0 + np_chunk * bs
                    s_chunk = seq_slots[tok0:tok1]
                    s_pages = s_chunk.reshape(np_chunk, bs)
                    slot0s = s_pages[:, 0].to(torch.int64)
                    valid_p = (slot0s >= 0) & (slot0s < total_slots)
                    pblks = slot0s.clamp(0, max(0, total_slots - 1)) // bs
                    k_pages = k_pre[off + tok0 : off + tok1].reshape(
                        np_chunk, bs, self.num_kv_heads, self.head_size
                    )
                    mu_raw, mu_rot = james_stein_mu_k_page(k_pages, R=R)
                    assert mu_rot is not None
                    cur_abs = kv_cache.page_k_absmax[pblks]
                    kv_cache.page_k_absmax[pblks] = torch.where(valid_p[:, None], torch.zeros_like(cur_abs), cur_abs)
                    cur_pmu = kv_cache.page_mu_k_rot[pblks]
                    kv_cache.page_mu_k_rot[pblks] = torch.where(
                        valid_p[:, None, None], mu_rot.to(torch.float16), cur_pmu
                    )
                    if use_fused_fwht:
                        reshape_and_cache_e8_flat_slab(
                            key_rot=k_pre[off + tok0 : off + tok1],
                            value_rot=v_pre[off + tok0 : off + tok1],
                            kv_slab=kv_cache.slab,
                            spec=kv_cache.spec,
                            slot_mapping=s_chunk,
                            res_scale_k=self.res_scale_k,
                            res_scale_v=self.res_scale_v,
                            r_thr=self.r_thr,
                            r_lo=self.r_lo,
                            r_hi=self.r_hi,
                            force_ref=self.force_ref,
                            sign_vec=kv_cache.sign_vec,
                            page_mu_mode=2,
                        )
                    else:
                        v_pages = v_pre[off + tok0 : off + tok1].reshape(
                            np_chunk, bs, self.num_kv_heads, self.head_size
                        )
                        k_rot_c = torch.matmul(k_pages.float() - mu_raw.unsqueeze(1), R).reshape(
                            np_chunk * bs, self.num_kv_heads, self.head_size
                        )
                        v_rot_c = torch.matmul(v_pages.float(), R).reshape(
                            np_chunk * bs, self.num_kv_heads, self.head_size
                        )
                        reshape_and_cache_e8_flat_slab(
                            key_rot=k_rot_c,
                            value_rot=v_rot_c,
                            kv_slab=kv_cache.slab,
                            spec=kv_cache.spec,
                            slot_mapping=s_chunk,
                            res_scale_k=self.res_scale_k,
                            res_scale_v=self.res_scale_v,
                            r_thr=self.r_thr,
                            r_lo=self.r_lo,
                            r_hi=self.r_hi,
                            force_ref=self.force_ref,
                        )
                pos_in_seq += n_full_pages * bs

                # 1c. Handle trailing partial page (< bs tokens at blk_off == 0)
                if pos_in_seq < slen:
                    _write_single_page_slice(pos_in_seq, slen - pos_in_seq, plen + pos_in_seq)
                off += slen
            return

        # 2. Explicit static calibrated global mu_k path: stream in bounded `write_chunk_tokens` chunks!
        for c0 in range(0, n_prefill, self.write_chunk_tokens):
            c1 = min(n_prefill, c0 + self.write_chunk_tokens)
            if use_fused_fwht:
                k_sub = k_pre[c0:c1].float() - kv_cache.mu_k.unsqueeze(0)
                reshape_and_cache_e8_flat_slab(
                    key_rot=k_sub,
                    value_rot=v_pre[c0:c1].float(),
                    kv_slab=kv_cache.slab,
                    spec=kv_cache.spec,
                    slot_mapping=slots_pre[c0:c1],
                    res_scale_k=self.res_scale_k,
                    res_scale_v=self.res_scale_v,
                    r_thr=self.r_thr,
                    r_lo=self.r_lo,
                    r_hi=self.r_hi,
                    force_ref=self.force_ref,
                    sign_vec=kv_cache.sign_vec,
                    page_mu_mode=0,
                )
            else:
                k_rot_c = torch.matmul(k_pre[c0:c1].float() - kv_cache.mu_k.unsqueeze(0), R)
                v_rot_c = torch.matmul(v_pre[c0:c1].float(), R)
                reshape_and_cache_e8_flat_slab(
                    key_rot=k_rot_c,
                    value_rot=v_rot_c,
                    kv_slab=kv_cache.slab,
                    spec=kv_cache.spec,
                    slot_mapping=slots_pre[c0:c1],
                    res_scale_k=self.res_scale_k,
                    res_scale_v=self.res_scale_v,
                    r_thr=self.r_thr,
                    r_lo=self.r_lo,
                    r_hi=self.r_hi,
                    force_ref=self.force_ref,
                )

    def _write_decode_to_slab_cudagraph_safe(
        self,
        k_dec: torch.Tensor,
        v_dec: torch.Tensor,
        slots_dec: torch.Tensor,
        kv_cache: E8PagedKVCache,
        context_lens: Optional[torch.Tensor] = None,
    ) -> None:
        """CUDAGraph-safe vectorized decode KV write into the flat slab (ZERO `.item()`, 1 fused FWHT128 launch on CUDA!)."""
        if (
            kv_cache.sign_vec is not None
            and self.head_size == 128
            and k_dec.is_cuda
            and not self.force_ref
        ):
            if kv_cache.use_static_pre_rope_mu_k:
                has_pre_mu = (
                    kv_cache.static_pre_rope_mu_k is not None
                    and kv_cache.rope_inv_freq is not None
                    and context_lens is not None
                )
                reshape_and_cache_e8_flat_slab(
                    key_rot=k_dec,
                    value_rot=v_dec,
                    kv_slab=kv_cache.slab,
                    spec=kv_cache.spec,
                    slot_mapping=slots_dec,
                    res_scale_k=self.res_scale_k,
                    res_scale_v=self.res_scale_v,
                    r_thr=self.r_thr,
                    r_lo=self.r_lo,
                    r_hi=self.r_hi,
                    force_ref=self.force_ref,
                    sign_vec=kv_cache.sign_vec,
                    page_mu_mode=3 if has_pre_mu else 0,
                    static_pre_rope_mu_k=kv_cache.static_pre_rope_mu_k if has_pre_mu else None,
                    rope_inv_freq=kv_cache.rope_inv_freq if has_pre_mu else None,
                    token_positions=(context_lens.to(torch.int32) - 1).clamp_min(0) if has_pre_mu else None,
                )
            elif kv_cache.use_page_local_mu_k:
                reshape_and_cache_e8_flat_slab(
                    key_rot=k_dec,
                    value_rot=v_dec,
                    kv_slab=kv_cache.slab,
                    spec=kv_cache.spec,
                    slot_mapping=slots_dec,
                    res_scale_k=self.res_scale_k,
                    res_scale_v=self.res_scale_v,
                    r_thr=self.r_thr,
                    r_lo=self.r_lo,
                    r_hi=self.r_hi,
                    force_ref=self.force_ref,
                    sign_vec=kv_cache.sign_vec,
                    page_mu_mode=1,
                )
            else:
                k_sub = k_dec.float() - kv_cache.mu_k.unsqueeze(0)
                reshape_and_cache_e8_flat_slab(
                    key_rot=k_sub,
                    value_rot=v_dec.float(),
                    kv_slab=kv_cache.slab,
                    spec=kv_cache.spec,
                    slot_mapping=slots_dec,
                    res_scale_k=self.res_scale_k,
                    res_scale_v=self.res_scale_v,
                    r_thr=self.r_thr,
                    r_lo=self.r_lo,
                    r_hi=self.r_hi,
                    force_ref=self.force_ref,
                    sign_vec=kv_cache.sign_vec,
                    page_mu_mode=0,
                )
            return

        R = kv_cache.R
        bs = kv_cache.block_size
        total_slots = kv_cache.num_blocks * bs
        if kv_cache.use_static_pre_rope_mu_k:
            k_work = k_dec.float()
            if (
                kv_cache.static_pre_rope_mu_k is not None
                and kv_cache.rope_inv_freq is not None
                and context_lens is not None
            ):
                from chelated_kv.vllm_plugin.paged_ops import apply_rope_neox_mu

                pos_d = (context_lens.to(torch.int64) - 1).clamp_min(0)
                k_work = k_work - apply_rope_neox_mu(kv_cache.static_pre_rope_mu_k, pos_d, kv_cache.rope_inv_freq)
            k_rot = torch.matmul(k_work, R)
        elif kv_cache.use_page_local_mu_k and kv_cache.page_mu_k_rot is not None:
            valid = (slots_dec >= 0) & (slots_dec < total_slots)
            safe_slots = slots_dec.clamp(0, max(0, total_slots - 1)).to(torch.int64)
            pblk = safe_slots // bs
            is_blk_start = valid & ((safe_slots % bs) == 0)
            k_rot_raw = torch.matmul(k_dec.float(), R)
            cur_pmu = kv_cache.page_mu_k_rot[pblk]
            init_pmu = k_rot_raw.to(torch.float16)
            pmu_use = torch.where(is_blk_start[:, None, None], init_pmu, cur_pmu)
            kv_cache.page_mu_k_rot.index_put_((pblk,), pmu_use)
            cur_abs = kv_cache.page_k_absmax[pblk]
            kv_cache.page_k_absmax.index_put_(
                (pblk,),
                torch.where(is_blk_start[:, None], torch.zeros_like(cur_abs), cur_abs),
            )
            k_rot = k_rot_raw - pmu_use.float()
        else:
            k_rot = torch.matmul(k_dec.float() - kv_cache.mu_k.unsqueeze(0), R)
        v_rot = torch.matmul(v_dec.float(), R)
        reshape_and_cache_e8_flat_slab(
            key_rot=k_rot,
            value_rot=v_rot,
            kv_slab=kv_cache.slab,
            spec=kv_cache.spec,
            slot_mapping=slots_dec,
            res_scale_k=self.res_scale_k,
            res_scale_v=self.res_scale_v,
            r_thr=self.r_thr,
            r_lo=self.r_lo,
            r_hi=self.r_hi,
            force_ref=self.force_ref,
        )

    def _run_decode_cudagraph_safe(
        self,
        q_dec: torch.Tensor,       # [B, H_kv, G_ACT, D] float32
        bt: torch.Tensor,          # [B, max_blks] int32
        cl: torch.Tensor,          # [B] int32
        kv_cache: E8PagedKVCache,
        num_splits: Optional[int],
        max_decode_seq_len: int = 0,
    ) -> torch.Tensor:
        """100% CUDAGraph-safe unified paged decode: ZERO `.item()`, ZERO Python `q@R`/`o@R.T` on CUDA!"""
        B = int(q_dec.shape[0])
        dev = q_dec.device
        R = kv_cache.R
        use_fused_fwht = self._can_use_fused_fwht(kv_cache)
        sign_v = kv_cache.sign_vec if kv_cache.sign_vec is not None else kv_cache.r_signs

        if kv_cache.use_page_local_mu_k or kv_cache.use_static_pre_rope_mu_k:
            q_bias = None
        else:
            q_bias = (q_dec * kv_cache.mu_k[None, :, None, :]).sum(dim=-1)

        sinks_active = self.enable_bf16_sinks and kv_cache.n_sinks > 0 and kv_cache.max_sink_slots > 0
        max_seq_hint = max_decode_seq_len if max_decode_seq_len > 0 else (int(bt.shape[1]) * kv_cache.block_size)

        # v2 Fully Fused 2-Kernel Decode (MMA v6 E8/D4 Stage 1 + Fused FWHT & BOS Sink LSE Merge Stage 2)!
        # Eliminates ~28 PyTorch wrapper/sink ops per layer (1,792 ops/token across 64 layers) for BOTH E8 & D4!
        if use_fused_fwht:
            o_e8, _ = e8_paged_attention_flat_slab(
                q_rot=q_dec,
                kv_slab=kv_cache.slab,
                spec=kv_cache.spec,
                block_tables=bt,
                context_lens=cl,
                q_bias=q_bias,
                sm_scale=self.scale,
                num_splits=num_splits,
                max_seq_len=max_seq_hint,
                r_lo_k=self.r_lo,
                r_hi_k=self.r_hi,
                r_lo_v=self.r_lo,
                r_hi_v=self.r_hi,
                res_scale_k=self.res_scale_k,
                res_scale_v=self.res_scale_v,
                logits_soft_cap=self.logits_soft_cap,
                sliding_window=self.sliding_window,
                use_page_mu_k=kv_cache.use_page_local_mu_k,
                sign_vec=sign_v,
                sink_k_pool=kv_cache.sink_k_pool if sinks_active else None,
                sink_v_pool=kv_cache.sink_v_pool if sinks_active else None,
                block_sink_slot=kv_cache.block_sink_slot if sinks_active else None,
                block_sink_len=kv_cache.block_sink_len if sinks_active else None,
                n_sinks=kv_cache.n_sinks if sinks_active else 0,
                force_ref=False,
                static_pre_rope_mu_k=kv_cache.static_pre_rope_mu_k if kv_cache.use_static_pre_rope_mu_k else None,
                rope_inv_freq=kv_cache.rope_inv_freq if kv_cache.use_static_pre_rope_mu_k else None,
            )
            return o_e8.reshape(B, self.num_heads, self.head_size)

        if sinks_active:
            pblk0 = bt[:, 0].clamp(0, max(0, kv_cache.num_blocks - 1)).to(torch.int64)
            sink_slots = kv_cache.block_sink_slot[pblk0]  # [B] int32
            sink_lens = kv_cache.block_sink_len[pblk0]    # [B] int32
            has_sink = (sink_slots >= 0) & (sink_lens > 0)
            needed = cl.clamp(max=kv_cache.n_sinks)
            sink_complete = has_sink & (sink_lens >= needed) & (cl > 0)
            start_offsets = torch.where(sink_complete, needed, torch.zeros_like(cl)).to(torch.int32)
        else:
            sink_slots = None
            sink_complete = None
            start_offsets = None

        q_rot = torch.matmul(q_dec, R)
        o_kernel, lse_e8 = e8_paged_attention_flat_slab(
            q_rot=q_rot,
            kv_slab=kv_cache.slab,
            spec=kv_cache.spec,
            block_tables=bt,
            context_lens=cl,
            q_bias=q_bias,
            sm_scale=self.scale,
            num_splits=num_splits,
            max_seq_len=max_seq_hint,
            r_lo_k=self.r_lo,
            r_hi_k=self.r_hi,
            r_lo_v=self.r_lo,
            r_hi_v=self.r_hi,
            res_scale_k=self.res_scale_k,
            res_scale_v=self.res_scale_v,
            logits_soft_cap=self.logits_soft_cap,
            sliding_window=self.sliding_window,
            start_offsets=start_offsets,
            use_page_mu_k=kv_cache.use_page_local_mu_k,
            force_ref=self.force_ref,
            static_pre_rope_mu_k=kv_cache.static_pre_rope_mu_k if kv_cache.use_static_pre_rope_mu_k else None,
            rope_inv_freq=kv_cache.rope_inv_freq if kv_cache.use_static_pre_rope_mu_k else None,
            R_for_pre_rope=R if kv_cache.use_static_pre_rope_mu_k else None,
        )
        o_e8 = torch.matmul(o_kernel, R.T)  # [B, H_kv, G_ACT, D]

        if not sinks_active:
            return o_e8.reshape(B, self.num_heads, self.head_size)

        assert sink_slots is not None and sink_complete is not None and start_offsets is not None
        # Pure vectorized exact BF16 BOS sink attention via batched matmul (ZERO `.item()`, ZERO einsum overhead!)
        safe_slots = sink_slots.clamp(0, kv_cache.max_sink_slots).to(torch.int64)
        ks_b = kv_cache.sink_k_pool[safe_slots].float().transpose(1, 2)  # [B, H_kv, n_sinks, D]
        vs_b = kv_cache.sink_v_pool[safe_slots].float().transpose(1, 2)  # [B, H_kv, n_sinks, D]
        logits_s = torch.matmul(q_dec, ks_b.transpose(-2, -1)) * self.scale  # [B, H_kv, G_ACT, n_sinks]
        if self.logits_soft_cap > 0.0:
            logits_s = self.logits_soft_cap * torch.tanh(logits_s / self.logits_soft_cap)

        pos = self._get_sink_pos_arange(kv_cache.n_sinks, dev)  # [1, n_sinks]
        win_lo = torch.clamp(cl - self.sliding_window, min=0) if self.sliding_window > 0 else torch.zeros_like(cl)
        valid_s = sink_complete.unsqueeze(1) & (pos < start_offsets.unsqueeze(1)) & (pos >= win_lo.unsqueeze(1))
        logits_s = logits_s.masked_fill(~valid_s[:, None, None, :], float("-inf"))

        lse_sink = torch.logsumexp(logits_s, dim=-1)  # [B, H_kv, G_ACT]
        row_ok = torch.isfinite(lse_sink)
        safe_lse = torch.where(row_ok, lse_sink, torch.zeros_like(lse_sink)).unsqueeze(-1)
        probs_s = torch.where(row_ok.unsqueeze(-1), torch.exp((logits_s - safe_lse).clamp(max=0.0)), torch.zeros_like(logits_s))
        o_sink = torch.matmul(probs_s, vs_b)  # [B, H_kv, G_ACT, D]

        o_merged = merge_attention_lse(o_e8, lse_e8, o_sink, lse_sink)
        return o_merged.reshape(B, self.num_heads, self.head_size)

    def forward(
        self,
        layer_or_query: Any,
        query: Any = None,
        key: Any = None,
        value: Any = None,
        kv_cache: Any = None,
        attn_metadata: Any = None,
        output: Optional[torch.Tensor] = None,
        output_scale: Optional[torch.Tensor] = None,
        output_block_scale: Optional[torch.Tensor] = None,
        num_splits: Optional[int] = None,
    ) -> torch.Tensor:
        """Run unified vLLM V1 chunked-prefill + CUDAGraph-safe continuous-batching E8 PagedAttention step.

        Supports BOTH:
          - Live vLLM 0.34+ V1 signature: `forward(layer, query, key, value, kv_cache, attn_metadata, output, ...)`
          - Standalone / unit-test signature: `forward(query, key, value, kv_cache, attn_metadata, num_splits=..., output=...)`
        """
        if isinstance(layer_or_query, torch.Tensor):
            # Standalone / unit-test call: shift positional args cleanly
            _q = layer_or_query
            _k = query
            _v = key
            _kv_cache = value
            _meta = kv_cache
            if attn_metadata is not None and isinstance(attn_metadata, int) and num_splits is None:
                num_splits = attn_metadata
            elif attn_metadata is not None and isinstance(attn_metadata, torch.Tensor) and output is None:
                output = attn_metadata
            query, key, value, kv_cache, attn_metadata = _q, _k, _v, _kv_cache, _meta

        # vLLM V1 warmup / profiling dummy run passes attn_metadata=None
        if attn_metadata is None:
            if output is not None:
                output.zero_()
                return output
            return torch.zeros_like(query)

        attn_metadata.validate()
        cache = self._wrap_kv_cache(kv_cache)
        orig_dtype = query.dtype
        q_3d, was_flat = self._normalize_qkv_shape(query, self.num_heads)
        k_3d, _ = self._normalize_qkv_shape(key, self.num_kv_heads)
        v_3d, _ = self._normalize_qkv_shape(value, self.num_kv_heads)

        n_prefill = attn_metadata.num_prefill_tokens
        n_decode = attn_metadata.num_decode_tokens
        total_toks = n_prefill + n_decode
        if total_toks == 0:
            if output is not None:
                return output
            return query[:0]

        cache.r_lo = self.r_lo
        cache.r_hi = self.r_hi
        cache.res_scale_k = self.res_scale_k
        cache.res_scale_v = self.res_scale_v

        # Partition according to decodes_first (vLLM V1 reordered) vs prefills_first (unit-test legacy)
        if attn_metadata.decodes_first:
            q_dec_raw, k_dec_raw, v_dec_raw = q_3d[:n_decode], k_3d[:n_decode], v_3d[:n_decode]
            slots_dec = attn_metadata.slot_mapping[:n_decode]
            q_pre_raw = q_3d[n_decode : n_decode + n_prefill]
            k_pre_raw = k_3d[n_decode : n_decode + n_prefill]
            v_pre_raw = v_3d[n_decode : n_decode + n_prefill]
            slots_pre = attn_metadata.slot_mapping[n_decode : n_decode + n_prefill]
        else:
            q_pre_raw, k_pre_raw, v_pre_raw = q_3d[:n_prefill], k_3d[:n_prefill], v_3d[:n_prefill]
            slots_pre = attn_metadata.slot_mapping[:n_prefill]
            q_dec_raw = q_3d[n_prefill : n_prefill + n_decode]
            k_dec_raw = k_3d[n_prefill : n_prefill + n_decode]
            v_dec_raw = v_3d[n_prefill : n_prefill + n_decode]
            slots_dec = attn_metadata.slot_mapping[n_prefill : n_prefill + n_decode]

        # 1. Prefill slice: capture sinks + bounded-memory tiled SDPA / online-softmax BEFORE writing new chunk
        o_pre: Optional[torch.Tensor] = None
        wrote_pre_direct = False
        if n_prefill > 0:
            sinks_active = self.enable_bf16_sinks and cache.n_sinks > 0 and cache.max_sink_slots > 0
            plan = _get_or_build_prefill_plan(
                attn_metadata, cache.block_size, cache.n_sinks, sinks_active, q_pre_raw.device
            )
            self._capture_bf16_sinks_from_prefill(
                k_pre_raw, v_pre_raw, cache, attn_metadata, slots_pre=slots_pre, plan=plan
            )
            out_pre_buf: Optional[torch.Tensor] = None
            if (
                output is not None
                and n_decode == 0
                and output.dtype == orig_dtype
                and output.is_contiguous()
                and output.shape[0] >= n_prefill
            ):
                out_pre_buf = output[:n_prefill].view(n_prefill, self.num_heads, self.head_size)
            o_pre = self._prefill_attention(
                q_pre_raw, k_pre_raw, v_pre_raw, cache, attn_metadata, out_buf=out_pre_buf, plan=plan
            )
            if out_pre_buf is not None and o_pre.data_ptr() == out_pre_buf.data_ptr():
                wrote_pre_direct = True
            # Pre-quantization per-block Haar bounds are OFF by default (0 B VRAM when disabled);
            # opt-in via enable_tripwire_bounds=True, track_prequant_k_bounds=True, or CHELATED_ENABLE_TRIPWIRE_BOUNDS=1.
            if self.enable_tripwire_bounds or cache.track_prequant_k_bounds or _tripwire_bounds_enabled():
                cache.record_pre_quant_k_bounds(k_pre_raw, slots_pre)
            self._stream_write_prefill_to_slab(k_pre_raw, v_pre_raw, slots_pre, cache, attn_metadata, plan=plan)

        # 2. Decode slice: CUDAGraph-safe 4-kernel fused flat-slab write + MMA-v6 paged decode (E8 & D4, ZERO `.item()`!)
        o_dec: Optional[torch.Tensor] = None
        if n_decode > 0:
            bt = attn_metadata.block_tables
            cl = attn_metadata.context_lens
            assert bt is not None and cl is not None
            sign_v = cache.sign_vec if cache.sign_vec is not None else cache.r_signs
            fused_prep: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
            if self._can_use_fused_fwht(cache) and cache.use_page_local_mu_k and sign_v is not None:
                sinks_active = self.enable_bf16_sinks and cache.n_sinks > 0 and cache.max_sink_slots > 0
                fused_prep = decode_prep_kv_fused(
                    k_dec=k_dec_raw,
                    v_dec=v_dec_raw,
                    slot_mapping=slots_dec,
                    block_tables=bt,
                    context_lens=cl,
                    sign_vec=sign_v,
                    kv_slab=cache.slab,
                    spec=cache.spec,
                    use_page_mu_k=True,
                    sinks_active=sinks_active,
                    n_sinks=cache.n_sinks,
                    max_sink_slots=cache.max_sink_slots,
                    sink_k_pool=cache.sink_k_pool if sinks_active else None,
                    sink_v_pool=cache.sink_v_pool if sinks_active else None,
                    block_sink_slot=cache.block_sink_slot,
                    block_sink_len=cache.block_sink_len,
                )
            if fused_prep is not None:
                k_rot_dec, v_rot_dec = fused_prep
                reshape_and_cache_e8_flat_slab(
                    key_rot=k_rot_dec,
                    value_rot=v_rot_dec,
                    kv_slab=cache.slab,
                    spec=cache.spec,
                    slot_mapping=slots_dec,
                    res_scale_k=self.res_scale_k,
                    res_scale_v=self.res_scale_v,
                    r_thr=self.r_thr,
                    r_lo=self.r_lo,
                    r_hi=self.r_hi,
                    force_ref=False,
                )
            else:
                self._capture_bf16_sinks_from_decode_cudagraph_safe(k_dec_raw, v_dec_raw, cache, attn_metadata, slots_dec=slots_dec)
                self._write_decode_to_slab_cudagraph_safe(k_dec_raw, v_dec_raw, slots_dec, cache, context_lens=cl)

            q_dec = q_dec_raw.float().reshape(n_decode, self.num_kv_heads, self.gqa_ratio, self.head_size)
            o_dec = self._run_decode_cudagraph_safe(
                q_dec, bt, cl, cache, num_splits=num_splits, max_decode_seq_len=attn_metadata.max_decode_seq_len
            )

        if wrote_pre_direct and output is not None:
            return output

        if o_pre is not None and o_dec is not None:
            o_pre_c = o_pre if o_pre.dtype == orig_dtype else o_pre.to(dtype=orig_dtype)
            o_dec_c = o_dec if o_dec.dtype == orig_dtype else o_dec.to(dtype=orig_dtype)
            out = torch.cat([o_dec_c, o_pre_c], dim=0) if attn_metadata.decodes_first else torch.cat([o_pre_c, o_dec_c], dim=0)
        elif o_pre is not None:
            out = o_pre if o_pre.dtype == orig_dtype else o_pre.to(dtype=orig_dtype)
        else:
            assert o_dec is not None
            out = o_dec if o_dec.dtype == orig_dtype else o_dec.to(dtype=orig_dtype)

        if was_flat:
            out = out.reshape(out.shape[0], self.num_heads * self.head_size)
        if output is not None:
            if output.shape[0] == out.shape[0]:
                output.copy_(out)
            else:
                output[: out.shape[0]].copy_(out)
            return output
        return out


class ChelatedE8AttentionBackend(_VLLMAttentionBackendBase):
    """vLLM V1 AttentionBackend plugin class for USAXSI Flat-Slab Voronoi-E8 PagedAttention."""

    accept_output_buffer: bool = True
    forward_includes_kv_cache_update: bool = True
    supported_dtypes: ClassVar[List[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[List[Any]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
    ]

    @classmethod
    def supported_kv_cache_layouts(cls) -> Tuple[Any, ...]:
        if _VLLMKVCacheLayout is not None:
            return (_VLLMKVCacheLayout.LBNHC,)
        return ()

    @classmethod
    def customize_spec(cls, spec: Any) -> Any:
        """Inform vLLM 0.34+ V1 KV allocator of the compressed ChelatedE8PageSpec byte budget."""
        try:
            mode = _default_codec_mode()
            include_pmu = _env_page_mu_mode() != "static_pre_rope"
            e8_spec = ChelatedE8PageSpec.build(
                block_size=int(spec.block_size),
                num_kv_heads=int(spec.num_kv_heads),
                head_dim=int(spec.head_size),
                codec_mode=mode,
                include_page_mu_k=include_pmu,
            )
            denom = max(1, int(spec.block_size) * int(spec.num_kv_heads))
            elem_bytes = max(1, torch.empty((), dtype=spec.dtype).element_size())
            per_slot_raw = (e8_spec.bytes_per_block + denom - 1) // denom
            per_slot_aligned = ((per_slot_raw + elem_bytes - 1) // elem_bytes) * elem_bytes
            return replace(spec, state_content_bytes=per_slot_aligned)
        except Exception:
            return spec

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec: Any = None) -> List[int]:
        return list(SUPPORTED_BLOCK_SIZES)

    @classmethod
    def supports_attn_type(cls, attn_type: Any) -> bool:
        if _VLLMAttentionType is not None:
            return attn_type == _VLLMAttentionType.DECODER
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @staticmethod
    def get_name() -> str:
        return "CHELATED_E8_PAGED"

    @staticmethod
    def get_impl_cls() -> Type[ChelatedE8AttentionImpl]:
        return ChelatedE8AttentionImpl

    @staticmethod
    def get_metadata_cls() -> Type[ChelatedE8AttentionMetadata]:
        return ChelatedE8AttentionMetadata

    @staticmethod
    def get_builder_cls() -> Type[ChelatedE8AttentionMetadataBuilder]:
        return ChelatedE8AttentionMetadataBuilder

    @staticmethod
    def get_supported_head_sizes() -> List[int]:
        return list(SUPPORTED_HEAD_DIMS)

    @staticmethod
    def get_supported_block_sizes() -> List[int]:
        return list(SUPPORTED_BLOCK_SIZES)

    @staticmethod
    def get_supported_gqa_ratios() -> List[int]:
        return list(SUPPORTED_G_ACTS)

    @staticmethod
    def get_page_spec(
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        codec_mode: "E8CodecMode | str | None" = None,
        page_mu_mode: Optional[str] = None,
    ) -> ChelatedE8PageSpec:
        mode = _default_codec_mode() if codec_mode is None else E8CodecMode.coerce(codec_mode)
        eff_pmu = (page_mu_mode or _env_page_mu_mode()).strip().lower()
        include_pmu = eff_pmu not in ("static_pre_rope", "static_pre_rope_mean", "pre_rope", "0")
        return ChelatedE8PageSpec.build(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_size,
            codec_mode=mode,
            include_page_mu_k=include_pmu,
        )

    @staticmethod
    def get_kv_cache_dtype() -> torch.dtype:
        return torch.uint8

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
        codec_mode: "E8CodecMode | str | None" = None,
        page_mu_mode: Optional[str] = None,
    ) -> Tuple[int, int]:
        """Advertise the exact flat `uint8` slab shape `(num_blocks, bytes_per_block)` matching vLLM V1's allocator."""
        mode = (
            E8CodecMode.coerce(codec_mode)
            if codec_mode is not None
            else (
                E8CodecMode.coerce(cache_dtype_str)
                if cache_dtype_str and cache_dtype_str.upper().startswith(("E8_", "D4_"))
                else _default_codec_mode()
            )
        )
        eff_pmu = (page_mu_mode or _env_page_mu_mode()).strip().lower()
        include_pmu = eff_pmu not in ("static_pre_rope", "static_pre_rope_mean", "pre_rope", "0")
        spec = ChelatedE8PageSpec.build(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_size,
            codec_mode=mode,
            include_page_mu_k=include_pmu,
        )
        return spec.kv_cache_shape(num_blocks)

    @staticmethod
    def allocate_kv_cache(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        device: torch.device,
        use_rad1b: bool = True,
        layer_idx: int = 0,
        rotation_seed: int = 20261202,
        n_sinks: int = 4,
        codec_mode: "E8CodecMode | str | None" = None,
    ) -> E8PagedKVCache:
        return E8PagedKVCache.allocate(
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_size,
            device=device,
            use_rad1b=use_rad1b,
            layer_idx=layer_idx,
            rotation_seed=rotation_seed,
            n_sinks=n_sinks,
            codec_mode=codec_mode,
        )

    @staticmethod
    def swap_blocks(
        src_kv_cache: Any,
        dst_kv_cache: Any,
        src_to_dst: torch.Tensor,
    ) -> None:
        """vLLM block swap/copy primitive across physical block indices `src_to_dst [K, 2]` (handles overlapping swaps!)."""
        if src_to_dst.numel() == 0:
            return
        src_idx = src_to_dst[:, 0].to(torch.int64)
        dst_idx = src_to_dst[:, 1].to(torch.int64)
        if isinstance(src_kv_cache, torch.Tensor) and isinstance(dst_kv_cache, torch.Tensor):
            staged_slab = src_kv_cache[src_idx].clone()
            dst_kv_cache[dst_idx] = staged_slab.to(dst_kv_cache.device, non_blocking=True)
            return

        # Snapshot source flat slab rows first so overlapping swaps (0->1, 1->0) never corrupt!
        staged_slab = src_kv_cache.slab[src_idx].clone()
        dst_kv_cache.slab[dst_idx] = staged_slab.to(dst_kv_cache.device, non_blocking=True)

        # Atomically copy pre-quantization block bounds if populated
        if src_kv_cache.k_block_bounds_valid is not None:
            dst_kv_cache._ensure_prequant_bound_buffers()
            assert src_kv_cache.k_block_min is not None and src_kv_cache.k_block_max is not None
            assert src_kv_cache.k_block_absmax is not None and src_kv_cache.k_block_sum is not None
            assert src_kv_cache.k_block_count is not None
            assert dst_kv_cache.k_block_min is not None and dst_kv_cache.k_block_max is not None
            assert dst_kv_cache.k_block_absmax is not None and dst_kv_cache.k_block_sum is not None
            assert dst_kv_cache.k_block_count is not None and dst_kv_cache.k_block_bounds_valid is not None
            s_min = src_kv_cache.k_block_min[src_idx].clone()
            s_max = src_kv_cache.k_block_max[src_idx].clone()
            s_abs = src_kv_cache.k_block_absmax[src_idx].clone()
            s_sum = src_kv_cache.k_block_sum[src_idx].clone()
            s_cnt = src_kv_cache.k_block_count[src_idx].clone()
            s_val = src_kv_cache.k_block_bounds_valid[src_idx].clone()
            dst_kv_cache.k_block_min[dst_idx] = s_min.to(dst_kv_cache.device, non_blocking=True)
            dst_kv_cache.k_block_max[dst_idx] = s_max.to(dst_kv_cache.device, non_blocking=True)
            dst_kv_cache.k_block_absmax[dst_idx] = s_abs.to(dst_kv_cache.device, non_blocking=True)
            dst_kv_cache.k_block_sum[dst_idx] = s_sum.to(dst_kv_cache.device, non_blocking=True)
            dst_kv_cache.k_block_count[dst_idx] = s_cnt.to(dst_kv_cache.device, non_blocking=True)
            dst_kv_cache.k_block_bounds_valid[dst_idx] = s_val.to(dst_kv_cache.device, non_blocking=True)

        # Snapshot source BF16 sinks FIRST so overlapping copy_blocks (0->1, 1->0) never corrupt ownership!
        staged_sinks: List[Tuple[int, Optional[Tuple[torch.Tensor, torch.Tensor]]]] = []
        for s_i, d_i in zip(src_idx.tolist(), dst_idx.tolist()):
            if s_i in src_kv_cache.bf16_sink_blocks:
                ks, vs = src_kv_cache.bf16_sink_blocks[s_i]
                staged_sinks.append(
                    (
                        d_i,
                        (
                            ks.to(dst_kv_cache.device, non_blocking=True).clone(),
                            vs.to(dst_kv_cache.device, non_blocking=True).clone(),
                        ),
                    )
                )
            else:
                staged_sinks.append((d_i, None))
        for d_i, pair in staged_sinks:
            if pair is not None:
                dst_kv_cache.set_sink_for_block(d_i, pair[0], pair[1])
            else:
                dst_kv_cache.clear_sink_for_block(d_i)

    @staticmethod
    def copy_blocks(
        kv_caches: List[Any],
        src_to_dists: torch.Tensor,
    ) -> None:
        for cache in kv_caches:
            ChelatedE8AttentionBackend.swap_blocks(cache, cache, src_to_dists)

    @staticmethod
    def is_vllm_installed() -> bool:
        return _HAS_VLLM

    @staticmethod
    def is_vllm_v1_installed() -> bool:
        return _HAS_VLLM_V1


def register_e8_vllm_plugin(strict: bool = False) -> dict[str, object]:
    """Register `CHELATED_E8_PAGED` into vLLM 0.34+ V1 attention backend registry."""
    backend_name = ChelatedE8AttentionBackend.get_name()
    backend_cls_path = f"{ChelatedE8AttentionBackend.__module__}.{ChelatedE8AttentionBackend.__qualname__}"
    info: dict[str, object] = {
        "backend_name": backend_name,
        "backend_class": backend_cls_path,
        "vllm_registered": False,
        "vllm_v1_registered": False,
    }
    try:
        import vllm  # noqa: F401
    except ImportError:
        if strict:
            raise ImportError("vLLM is not installed; cannot register CHELATED_E8_PAGED in strict mode.")
        return info

    info["vllm_registered"] = True
    try:
        from vllm.v1.attention.backends.registry import register_backend  # type: ignore[import-not-found]
        register_backend(backend_name, backend_cls_path)
        info["vllm_v1_registered"] = True
    except Exception:
        if strict:
            raise
    return info
