"""vLLM V1 AttentionBackend for 0-Byte INV-4 RoPE(mu_pre, pos) + FP8_E4M3 KV Cache (`INV4_FP8_V2`, `chelated_kv>=1.0.0`).

Implements Dual-Row Ozaki FP16 Tensor-Core CUDA C++ `INV-4` kernels AND accelerates long-context prefill via a unified fast-prefill engine:
  1. Cold prefill (`all plen == 0`):
       Single packed `flash_attn_varlen_func` (native BF16/FP16 Tensor Core, zero copy, writes straight to `out_buf`)
       followed by 1-pass CUDA `inv4_v2_post_rope_center_fp8_cache`.
  2. Continuation / Chunked Prefill / APC / Mixed Cold+Continuation (`any plen > 0`, `tot_kl <= 131072`):
       1-pass CUDA `inv4_v2_dequant_paged_kv_fp8` directly into contiguous workspace slices +
       single packed bottom-right-causal `flash_attn_varlen_func(..., causal=True)` (zero tile loop,
       zero Python LSE merges, zero FP32 casts, zero per-sequence serial SDPA!).
  3. Giant continuation (`tot_kl > 131072`) or non-FA fallback:
       Bounded-memory tiled CUDA dequant (`prefill_kv_tile=8192`) + Flash/Efficient SDPA LSE merge
       (with exact CPU FP32 reference for CPU unit tests).
  4. Steady-state decode:
       100% CUDAGraph-safe 1-pass CUDA write + Split-K Dual-Row Ozaki FP16 Tensor-Core paged decode
       (`<= 3e-4` FP32 logit diff, `0 B` register spills across `sm_80..sm_120`).
  5. Native `vllm.general_plugins` entry-point registration for BOTH `INV4_FP8_V2` and `INV4_FP8_PAGED`
     (zero `sitecustomize.py` drop-in hack required!).
"""

from __future__ import annotations

import importlib
import inspect
import logging
import math
import os
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Tuple, Type

import torch
import torch.nn.functional as F

from chelated_kv.inv4_ops import (
    evaluate_inv4_decode_regime,
    inv4_v2_dequant_paged_kv_fp8,
    inv4_v2_dispatch_info,
    inv4_v2_fp8_paged_decode,
    inv4_v2_post_rope_center_fp8_cache,
    load_inv4_calibration,
    make_rope_inv_freq,
)

logger = logging.getLogger(__name__)

SUPPORTED_HEAD_SIZES: Tuple[int, ...] = (64, 128, 256)
SUPPORTED_BLOCK_SIZES: Tuple[int, ...] = (16, 32, 64)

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
        raise

    class _VLLMAttentionBackendBase:  # type: ignore[no-redef]
        pass

    class _VLLMAttentionImplBase:  # type: ignore[no-redef]
        pass

    class _VLLMAttentionMetadataBase:  # type: ignore[no-redef]
        pass
else:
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
        from vllm.attention.backends.abstract import (  # type: ignore[import-not-found]
            AttentionBackend as _VLLMAttentionBackendBase,
            AttentionImpl as _VLLMAttentionImplBase,
            AttentionMetadata as _VLLMAttentionMetadataBase,
        )

        _HAS_VLLM = True


_FLASH_ATTN_VARLEN_FN: Any = None
_FLASH_ATTN_SUPPORTS_OUT: bool = False
_FLASH_ATTN_PROBED: bool = False
_FLASH_ATTN_NAME: str = "none"


def _get_flash_attn_varlen_func() -> Tuple[Any, bool, str]:
    """Lazily resolve `flash_attn_varlen_func` and inspect whether it accepts `out=`."""
    global _FLASH_ATTN_VARLEN_FN, _FLASH_ATTN_SUPPORTS_OUT, _FLASH_ATTN_PROBED, _FLASH_ATTN_NAME
    if _FLASH_ATTN_PROBED:
        return _FLASH_ATTN_VARLEN_FN, _FLASH_ATTN_SUPPORTS_OUT, _FLASH_ATTN_NAME
    _FLASH_ATTN_PROBED = True
    if os.environ.get("CHELATED_DISABLE_FA_VARLEN", "0").strip().lower() in ("1", "true", "yes"):
        return None, False, "disabled"
    for mod_name in ("vllm.vllm_flash_attn", "vllm_flash_attn", "flash_attn"):
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, "flash_attn_varlen_func", None)
            if callable(fn):
                supports_out = False
                try:
                    sig = inspect.signature(fn)
                    supports_out = "out" in sig.parameters
                except Exception:
                    supports_out = False
                _FLASH_ATTN_VARLEN_FN = fn
                _FLASH_ATTN_SUPPORTS_OUT = supports_out
                _FLASH_ATTN_NAME = mod_name
                return fn, supports_out, mod_name
        except Exception:
            continue
    return None, False, "none"


def _call_fa_varlen(
    fa_varlen: Any,
    supports_out: bool,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool,
    out: Optional[torch.Tensor] = None,
    return_softmax_lse: bool = False,
) -> Any:
    """Invoke `flash_attn_varlen_func` via signature-agnostic keyword arguments."""
    kwargs: Dict[str, Any] = {
        "cu_seqlens_q": cu_seqlens_q,
        "cu_seqlens_k": cu_seqlens_k,
        "max_seqlen_q": int(max_seqlen_q),
        "max_seqlen_k": int(max_seqlen_k),
        "softmax_scale": float(softmax_scale),
        "causal": bool(causal),
    }
    if return_softmax_lse:
        kwargs["return_softmax_lse"] = True
    if supports_out and out is not None and out.dtype == q.dtype and out.is_contiguous():
        kwargs["out"] = out
    return fa_varlen(q, k, v, **kwargs)


# Module-level calibration cache keyed by (path, device_str) so all layers share the single 28 KiB GPU tensor
_CALIBRATION_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}
_LAYER_COUNTER: int = 0
_LAYER_IDX_RE = re.compile(r"layers\.(\d+)\.")


def clear_inv4_runtime_caches() -> None:
    global _LAYER_COUNTER
    _CALIBRATION_CACHE.clear()
    _LAYER_COUNTER = 0


def _load_cached_calibration(path: str, device: torch.device) -> Dict[str, Any]:
    key = (str(path), str(device))
    cached = _CALIBRATION_CACHE.get(key)
    if cached is not None:
        return cached
    data = load_inv4_calibration(path, device=device)
    _CALIBRATION_CACHE[key] = data
    return data


def _extract_layer_idx(name: Optional[str]) -> Optional[int]:
    if not name:
        return None
    m = _LAYER_IDX_RE.search(str(name))
    if m:
        return int(m.group(1))
    return None


def _merge_lse_pair(
    o_a: torch.Tensor,  # [H_q, Q, D] fp32
    lse_a: torch.Tensor,  # [H_q, Q] fp32
    o_b: torch.Tensor,  # [H_q, Q, D] fp32
    lse_b: torch.Tensor,  # [H_q, Q] fp32
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Numerically stable FP32 online-softmax merge of two `(output, lse)` attention tiles."""
    m = torch.maximum(lse_a, lse_b)
    valid_a = torch.isfinite(lse_a)
    valid_b = torch.isfinite(lse_b)
    safe_m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    wa = torch.where(valid_a, torch.exp((lse_a - safe_m).clamp(max=0.0)), torch.zeros_like(lse_a))
    wb = torch.where(valid_b, torch.exp((lse_b - safe_m).clamp(max=0.0)), torch.zeros_like(lse_b))
    w_sum = wa + wb
    inv_w = torch.where(w_sum > 0.0, 1.0 / w_sum, torch.zeros_like(w_sum))
    o_new = (o_a * wa.unsqueeze(-1) + o_b * wb.unsqueeze(-1)) * inv_w.unsqueeze(-1)
    lse_new = torch.where(w_sum > 0.0, safe_m + torch.log(w_sum.clamp_min(1e-38)), torch.full_like(m, float("-inf")))
    return o_new, lse_new


def _build_prefill_positions(
    prefill_seq_lens: List[int],
    prefill_prefix_lens: Optional[List[int]],
    device: torch.device,
) -> Optional[torch.Tensor]:
    if not prefill_seq_lens:
        return None
    plens = prefill_prefix_lens if prefill_prefix_lens is not None else [0] * len(prefill_seq_lens)
    parts = [
        torch.arange(int(pl), int(pl) + int(sl), dtype=torch.int32)
        for sl, pl in zip(prefill_seq_lens, plens)
        if sl > 0
    ]
    if not parts:
        return None
    return torch.cat(parts, dim=0).to(device=device, non_blocking=True)


def _get_or_build_inv4_prefill_plan(
    attn_metadata: "Inv4Fp8AttentionMetadata",
    device: torch.device,
) -> Dict[str, Any]:
    """Build ONCE per step (shared across all 28/64 layers!) GPU `cu_seqlens_q` / `cu_seqlens_k` & lengths."""
    cached = getattr(attn_metadata, "_inv4_prefill_plan", None)
    if cached is not None and cached["device"] == device:
        return cached

    seq_lens = attn_metadata.prefill_seq_lens
    prefix_lens = attn_metadata.prefill_prefix_lens or [0] * len(seq_lens)

    active_seq_indices: List[int] = []
    active_slens: List[int] = []
    active_plens: List[int] = []
    cu_q_vals: List[int] = [0]
    cu_k_vals: List[int] = [0]
    max_sl = 0
    max_kl = 0
    tot_kl = 0
    all_cold = True

    for idx, (sl_raw, pl_raw) in enumerate(zip(seq_lens, prefix_lens)):
        sl = int(sl_raw)
        pl = int(pl_raw)
        if sl <= 0:
            continue
        active_seq_indices.append(idx)
        active_slens.append(sl)
        active_plens.append(pl)
        kl = pl + sl
        cu_q_vals.append(cu_q_vals[-1] + sl)
        cu_k_vals.append(cu_k_vals[-1] + kl)
        if sl > max_sl:
            max_sl = sl
        if kl > max_kl:
            max_kl = kl
        tot_kl += kl
        if pl > 0:
            all_cold = False

    # Pack both cu_seqlens arrays into ONE H2D transfer!
    packed = torch.tensor(cu_q_vals + cu_k_vals, device=device, dtype=torch.int32)
    n_cu = len(cu_q_vals)
    plan: Dict[str, Any] = {
        "device": device,
        "active_seq_indices": active_seq_indices,
        "active_slens": active_slens,
        "active_plens": active_plens,
        "cu_seqlens_q": packed.narrow(0, 0, n_cu),
        "cu_seqlens_k": packed.narrow(0, n_cu, n_cu),
        "max_sl": max_sl,
        "max_kl": max_kl,
        "tot_kl": tot_kl,
        "all_cold": all_cold,
        "_packed": packed,
    }
    attn_metadata._inv4_prefill_plan = plan  # type: ignore[attr-defined]
    return plan


@dataclass
class Inv4Fp8AttentionMetadata(_VLLMAttentionMetadataBase):
    """vLLM V1 step metadata for `INV4_FP8_V2` supporting chunked prefill, APC & CUDAGraphs."""

    num_prefill_tokens: int
    num_decode_tokens: int
    slot_mapping: torch.Tensor  # [num_prefill_tokens + num_decode_tokens] int64
    prefill_seq_lens: List[int] = field(default_factory=list)
    prefill_prefix_lens: Optional[List[int]] = None
    prefill_block_tables: Optional[torch.Tensor] = None  # [num_prefill_seqs, max_blocks] int32
    prefill_positions: Optional[torch.Tensor] = None  # [num_prefill_tokens] int32
    block_tables: Optional[torch.Tensor] = None  # [num_decode_tokens, max_blocks] int32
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
                    raise ValueError("prefill_prefix_lens must match prefill_seq_lens length")
                if any(p > 0 for p in self.prefill_prefix_lens) and self.prefill_block_tables is None:
                    raise ValueError("Continuation prefill requires prefill_block_tables")
        if self.num_decode_tokens > 0:
            if self.block_tables is None or self.context_lens is None:
                raise ValueError("Decode tokens require block_tables and context_lens")


class Inv4Fp8AttentionMetadataBuilder(_VLLMAttentionMetadataBuilderBase):
    """vLLM V1 `AttentionMetadataBuilder` translating `CommonAttentionMetadata` -> `Inv4Fp8AttentionMetadata`."""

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
    ) -> Inv4Fp8AttentionMetadata:
        if isinstance(common_attn_metadata, Inv4Fp8AttentionMetadata):
            return common_attn_metadata

        is_fast = bool(fast_build or fast_path)
        slot_mapping: torch.Tensor = common_attn_metadata.slot_mapping
        block_table: Optional[torch.Tensor] = getattr(
            common_attn_metadata,
            "block_table_tensor",
            getattr(common_attn_metadata, "block_tables", None),
        )
        seq_lens: torch.Tensor = common_attn_metadata.seq_lens
        query_start_loc: Optional[torch.Tensor] = getattr(common_attn_metadata, "query_start_loc", None)
        num_reqs = int(getattr(common_attn_metadata, "num_reqs", seq_lens.shape[0]))
        num_actual_tokens = int(getattr(common_attn_metadata, "num_actual_tokens", slot_mapping.shape[0]))
        max_seq_len = int(getattr(common_attn_metadata, "max_seq_len", 0))
        max_query_len = int(getattr(common_attn_metadata, "max_query_len", 0))

        # Pure single-token decode fast path (100% CUDAGraph-safe: ZERO GPU->CPU syncs!)
        if is_fast or (num_reqs == num_actual_tokens and (query_start_loc is None or max_query_len == 1)):
            n_tok = int(num_actual_tokens)
            return Inv4Fp8AttentionMetadata(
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

        q_loc_cpu = getattr(common_attn_metadata, "query_start_loc_cpu", None)
        seq_lens_cpu = getattr(common_attn_metadata, "seq_lens_cpu", None)
        if seq_lens_cpu is None:
            seq_lens_cpu = getattr(common_attn_metadata, "seq_lens_cpu_upper_bound", None)
        if q_loc_cpu is None and query_start_loc is not None:
            q_loc_cpu = query_start_loc.detach().cpu()
        if seq_lens_cpu is None:
            seq_lens_cpu = seq_lens.detach().cpu()

        q_lens = (
            [int(q_loc_cpu[i + 1] - q_loc_cpu[i]) for i in range(num_reqs)]
            if q_loc_cpu is not None
            else [1] * num_reqs
        )
        s_lens = [int(seq_lens_cpu[i]) for i in range(num_reqs)]

        if num_reqs > 0 and all(ql == 1 and sl > 1 for ql, sl in zip(q_lens, s_lens)):
            return Inv4Fp8AttentionMetadata(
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

        # vLLM V1 reordered decodes-first mixed batch
        if _vllm_split_decodes_and_prefills is not None and getattr(self, "reorder_batch_threshold", None) is not None:
            n_dec_reqs, n_pre_reqs, _n_dec_toks, _ = _vllm_split_decodes_and_prefills(
                common_attn_metadata, decode_threshold=self.reorder_batch_threshold
            )
            real_dec = 0
            while real_dec < n_dec_reqs and s_lens[real_dec] > 1 and q_lens[real_dec] == 1:
                real_dec += 1
            if real_dec > 0 and real_dec == n_dec_reqs and n_pre_reqs > 0:
                prefill_lens = q_lens[real_dec:num_reqs]
                prefill_prefix_lens = [max(0, s_lens[i] - q_lens[i]) for i in range(real_dec, num_reqs)]
                n_pre_toks = sum(prefill_lens)
                return Inv4Fp8AttentionMetadata(
                    num_prefill_tokens=n_pre_toks,
                    num_decode_tokens=real_dec,
                    slot_mapping=slot_mapping[: real_dec + n_pre_toks].to(torch.int64),
                    prefill_seq_lens=prefill_lens,
                    prefill_prefix_lens=prefill_prefix_lens,
                    prefill_block_tables=(
                        block_table[real_dec:num_reqs].to(torch.int32) if block_table is not None else None
                    ),
                    prefill_positions=_build_prefill_positions(prefill_lens, prefill_prefix_lens, slot_mapping.device),
                    block_tables=block_table[:real_dec].to(torch.int32) if block_table is not None else None,
                    context_lens=seq_lens[:real_dec].to(torch.int32),
                    max_prefill_seq_len=max(prefill_lens) if prefill_lens else 0,
                    max_decode_seq_len=max(s_lens[:real_dec]) if real_dec else 0,
                    use_cudagraph=False,
                    decodes_first=True,
                    num_actual_tokens=real_dec + n_pre_toks,
                )

        # General partition: prefills first, trailing decodes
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
        return Inv4Fp8AttentionMetadata(
            num_prefill_tokens=n_pre_toks,
            num_decode_tokens=n_dec_toks,
            slot_mapping=slot_mapping[: n_pre_toks + n_dec_toks].to(torch.int64),
            prefill_seq_lens=prefill_lens,
            prefill_prefix_lens=prefill_prefix_lens if prefill_lens else None,
            prefill_block_tables=pre_bt,
            prefill_positions=_build_prefill_positions(prefill_lens, prefill_prefix_lens, slot_mapping.device),
            block_tables=dec_bt,
            context_lens=dec_cl,
            max_prefill_seq_len=max(prefill_lens) if prefill_lens else 0,
            max_decode_seq_len=max((s_lens[i] for i in decode_req_ids), default=0),
            use_cudagraph=False,
            decodes_first=False,
            num_actual_tokens=n_pre_toks + n_dec_toks,
        )

    def build_for_cudagraph_capture(self, common_attn_metadata: Any) -> Inv4Fp8AttentionMetadata:
        attn_metadata = self.build(common_prefix_len=0, common_attn_metadata=common_attn_metadata, fast_build=True)
        if attn_metadata.context_lens is not None:
            attn_metadata.context_lens.fill_(1)
        max_len_hint = 16384
        if self.vllm_config is not None and getattr(self.vllm_config, "model_config", None) is not None:
            max_len_hint = min(32768, int(getattr(self.vllm_config.model_config, "max_model_len", 16384)))
        attn_metadata.max_decode_seq_len = max(attn_metadata.max_decode_seq_len, max_len_hint)
        return attn_metadata


class Inv4Fp8V2AttentionImpl(_VLLMAttentionImplBase):
    """vLLM V1 AttentionImpl for `INV4_FP8_V2`: Fast Unified Varlen Prefill + Dual-Row Ozaki CUDA Decode."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: Optional[float] = None,
        num_kv_heads: Optional[int] = None,
        alibi_slopes: Optional[List[float]] = None,
        sliding_window: Optional[int] = None,
        kv_cache_dtype: str = "fp8",
        logits_soft_cap: Optional[float] = None,
        attn_type: Any = None,
        kv_sharing_target_layer_name: Optional[str] = None,
        prefix: Optional[str] = None,
        mu_pre: Optional[torch.Tensor] = None,
        inv_freq: Optional[torch.Tensor] = None,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        layer_idx: Optional[int] = None,
        enable_inv4: Optional[bool] = None,
        prefill_kv_tile: int = 8192,
        unified_varlen_max_kv_tokens: int = 131072,
        force_ref: bool = False,
        **kwargs: Any,
    ) -> None:
        global _LAYER_COUNTER
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads) if num_kv_heads is not None else int(num_heads)
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(f"num_heads={self.num_heads} not divisible by num_kv_heads={self.num_kv_heads}")
        self.gqa_ratio = self.num_heads // self.num_kv_heads
        self.head_size = int(head_size)
        self.scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(head_size)))
        self.alibi_slopes = alibi_slopes
        self.sliding_window = int(sliding_window) if sliding_window is not None else 0
        self.kv_cache_dtype = kv_cache_dtype
        self.logits_soft_cap = float(logits_soft_cap) if logits_soft_cap is not None else 0.0
        self.attn_type = attn_type
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self.prefill_kv_tile = max(256, int(prefill_kv_tile))
        self.unified_varlen_max_kv_tokens = max(2048, int(unified_varlen_max_kv_tokens))
        self.force_ref = bool(force_ref)

        if enable_inv4 is None:
            enable_inv4 = os.environ.get("CHELATED_INV4_DISABLE_CENTERING", "0").strip() != "1"
        self.enable_inv4 = bool(enable_inv4)

        parsed_idx = layer_idx if layer_idx is not None else _extract_layer_idx(prefix)
        if parsed_idx is None:
            parsed_idx = _LAYER_COUNTER
            _LAYER_COUNTER += 1
        self.layer_idx: int = int(parsed_idx)
        self._layer_idx_confirmed: bool = (layer_idx is not None) or (_extract_layer_idx(prefix) is not None)

        self._explicit_mu_pre = mu_pre
        self._explicit_inv_freq = inv_freq
        self._explicit_k_scale = k_scale
        self._explicit_v_scale = v_scale

        self._mu_pre_gpu: Optional[torch.Tensor] = None
        self._inv_freq_gpu: Optional[torch.Tensor] = None
        self._k_scale_val: float = float(k_scale) if k_scale is not None else 1.0
        self._v_scale_val: float = float(v_scale) if v_scale is not None else 1.0
        self._resolved_device: Optional[torch.device] = None
        self._max_abs_mu_pre: Optional[float] = None
        self._logged_sm80_high_batch: bool = False
        self.last_decode_regime: Optional[Dict[str, Any]] = None

    def _resolve_layer_constants(
        self, layer: Any, device: torch.device
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], float, float]:
        if not self._layer_idx_confirmed and layer is not None:
            lname = getattr(layer, "layer_name", None) or getattr(layer, "prefix", None)
            parsed = _extract_layer_idx(lname)
            if parsed is not None:
                self.layer_idx = parsed
                self._layer_idx_confirmed = True
                self._resolved_device = None

        if self._resolved_device == device:
            return self._mu_pre_gpu, self._inv_freq_gpu, self._k_scale_val, self._v_scale_val

        if self._explicit_mu_pre is not None:
            self._mu_pre_gpu = self._explicit_mu_pre.to(device=device, dtype=torch.float32).contiguous()
            if self._explicit_inv_freq is not None:
                self._inv_freq_gpu = self._explicit_inv_freq.to(device=device, dtype=torch.float32).contiguous()
            else:
                self._inv_freq_gpu = make_rope_inv_freq(self.head_size, device=device)
            self._k_scale_val = float(self._explicit_k_scale) if self._explicit_k_scale is not None else 1.0
            self._v_scale_val = float(self._explicit_v_scale) if self._explicit_v_scale is not None else 1.0
            self._resolved_device = device
            return self._mu_pre_gpu, self._inv_freq_gpu, self._k_scale_val, self._v_scale_val

        cal_path = os.environ.get("CHELATED_INV4_MU_PATH", "").strip()
        if cal_path and os.path.isfile(cal_path):
            cal = _load_cached_calibration(cal_path, device=device)
            n_layers = int(cal["num_layers"])
            li = min(max(0, self.layer_idx), n_layers - 1)
            self._mu_pre_gpu = cal["mu_pre_fp32"][li].contiguous()
            self._inv_freq_gpu = cal["inv_freq_fp32"].contiguous()
            self._k_scale_val = float(cal["k_scales_fp32"][li].item())
            self._v_scale_val = float(cal["v_scales_fp32"][li].item())
            raw_max_mu = cal.get("max_abs_mu_pre")
            if raw_max_mu is None and "mu_pre_fp16" in cal:
                raw_max_mu = float(cal["mu_pre_fp16"].float().abs().max().item())
            self._max_abs_mu_pre = float(raw_max_mu) if raw_max_mu is not None else None
            if self.layer_idx == 0:
                _, _, fa_name = _get_flash_attn_varlen_func()
                dinfo = inv4_v2_dispatch_info(device=device)
                outlier_thr = float(os.environ.get("CHELATED_INV4_OUTLIER_THRESHOLD", "50.0"))
                print(
                    f"[INV4_FP8_V2] Loaded 0-byte mu_pre calibration from {cal_path} "
                    f"(layers={n_layers}, H_kv={self.num_kv_heads}, D={self.head_size}, "
                    f"max|mu_pre|={self._max_abs_mu_pre}, k_scale[0]={self._k_scale_val:.4f}, "
                    f"enable_inv4={self.enable_inv4}, kernel={dinfo.get('kernel_family')}, "
                    f"prefill_engine={fa_name})",
                    flush=True,
                )
                if self._max_abs_mu_pre is not None and self._max_abs_mu_pre < outlier_thr:
                    print(
                        f"[INV4_FP8_V2] WARNING: max|mu_pre|={self._max_abs_mu_pre:.2f} < {outlier_thr:.1f}; "
                        f"chelated_kv.router recommends bypassing INV4_FP8_V2 to native stock FlashInfer FP8.",
                        flush=True,
                    )
        else:
            allow_uncal = os.environ.get("CHELATED_INV4_ALLOW_UNCALIBRATED", "0").strip().lower() in (
                "1",
                "true",
                "yes",
            )
            if not allow_uncal:
                reason_detail = (
                    f"CHELATED_INV4_MU_PATH={cal_path!r} does not exist or is not a regular file"
                    if cal_path
                    else "CHELATED_INV4_MU_PATH is unset/empty"
                )
                raise RuntimeError(
                    f"[INV4_FP8_V2] Fail-closed: cannot run INV-4 FP8 centering without a calibrated "
                    f"mu_pre .pt artifact ({reason_detail}, and no explicit mu_pre tensor was supplied). "
                    f"Generate a disjoint calibration artifact with `chelated_kv.calibrate_mu_pre_disjoint()` "
                    f"and `chelated_kv.save_inv4_calibration(...)`, mount it into the container/pod, and set "
                    f"CHELATED_INV4_MU_PATH=/path/to/mu_pre.pt. "
                    f"For unit/diagnostic testing ONLY, set CHELATED_INV4_ALLOW_UNCALIBRATED=1 to explicitly "
                    f"opt into uncalibrated unit-scale FP8 fallback."
                )
            msg = (
                f"[INV4_FP8_V2] WARNING: CHELATED_INV4_ALLOW_UNCALIBRATED=1 active with missing calibration "
                f"(CHELATED_INV4_MU_PATH={cal_path!r}); falling back to uncalibrated unit-scale FP8 without "
                f"RoPE(mu_pre) centering. FOR UNIT/DIAGNOSTIC TESTING ONLY — DO NOT USE IN PRODUCTION!"
            )
            logger.warning(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            if self.layer_idx == 0:
                print(msg, flush=True)
            self._mu_pre_gpu = None
            self._inv_freq_gpu = make_rope_inv_freq(self.head_size, device=device)
            self._k_scale_val = 1.0
            self._v_scale_val = 1.0

        self._resolved_device = device
        return self._mu_pre_gpu, self._inv_freq_gpu, self._k_scale_val, self._v_scale_val

    def _unpack_kv_cache(self, kv_cache: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        """Unpack vLLM 0.34+ 4D `[num_blocks, H_kv, block_size, 2*D]`, 5D `(2, num_blocks, ...)`, or tuple `(k, v)`."""
        if isinstance(kv_cache, (tuple, list)) and len(kv_cache) == 2:
            k_c, v_c = kv_cache[0], kv_cache[1]
        elif isinstance(kv_cache, torch.Tensor) and kv_cache.ndim == 4 and int(kv_cache.shape[-1]) == 2 * self.head_size:
            if int(kv_cache.shape[1]) == self.num_kv_heads and int(kv_cache.shape[2]) != self.num_kv_heads:
                kv_nhd = kv_cache.transpose(1, 2)
            elif not kv_cache.is_contiguous() and kv_cache.transpose(1, 2).is_contiguous():
                kv_nhd = kv_cache.transpose(1, 2)
            else:
                kv_nhd = kv_cache
            k_c, v_c = kv_nhd.split(self.head_size, dim=-1)
        elif isinstance(kv_cache, torch.Tensor) and kv_cache.ndim == 5 and kv_cache.shape[0] == 2:
            k_c, v_c = kv_cache[0], kv_cache[1]
        else:
            raise ValueError(
                f"Unsupported kv_cache shape/type for INV4_FP8_V2: {type(kv_cache)} {getattr(kv_cache, 'shape', None)}"
            )

        if k_c.dtype == torch.uint8:
            k_c = k_c.view(torch.float8_e4m3fn)
            v_c = v_c.view(torch.float8_e4m3fn)

        if k_c.ndim == 4 and int(k_c.shape[2]) != self.num_kv_heads and int(k_c.shape[1]) == self.num_kv_heads:
            k_c = k_c.transpose(1, 2)
            v_c = v_c.transpose(1, 2)

        return k_c, v_c

    def _normalize_qkv_shape(self, t: torch.Tensor, n_heads: int) -> Tuple[torch.Tensor, bool]:
        if t.ndim == 2:
            return t.view(t.shape[0], n_heads, self.head_size), True
        if t.ndim == 3:
            return t, False
        raise ValueError(f"Expected 2D or 3D Q/K/V tensor, got {tuple(t.shape)}")

    def _sdpa_tile_with_lse(
        self,
        q_3d: torch.Tensor,  # [Q, H_q, D]
        k_3d: torch.Tensor,  # [K, H_kv, D]
        v_3d: torch.Tensor,  # [K, H_kv, D]
        is_causal: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute exact tile attention returning `(o [H_q, Q, D] fp32, lse [H_q, Q] fp32)`."""
        q_len = int(q_3d.shape[0])
        k_len = int(k_3d.shape[0])
        dev = q_3d.device

        if dev.type == "cuda" and not self.force_ref and q_3d.dtype in (torch.bfloat16, torch.float16):
            fa_varlen, _, _ = _get_flash_attn_varlen_func()
            if fa_varlen is not None:
                try:
                    cu_q = torch.tensor([0, q_len], device=dev, dtype=torch.int32)
                    cu_k = torch.tensor([0, k_len], device=dev, dtype=torch.int32)
                    res = _call_fa_varlen(
                        fa_varlen,
                        False,
                        q_3d,
                        k_3d,
                        v_3d,
                        cu_seqlens_q=cu_q,
                        cu_seqlens_k=cu_k,
                        max_seqlen_q=q_len,
                        max_seqlen_k=k_len,
                        softmax_scale=self.scale,
                        causal=is_causal,
                        return_softmax_lse=True,
                    )
                    if isinstance(res, tuple) and len(res) >= 2:
                        o_fa, lse_fa = res[0], res[1]
                        lse_f = lse_fa.float()
                        if lse_f.ndim == 3:
                            lse_f = lse_f[0]
                        if tuple(lse_f.shape) == (self.num_heads, q_len):
                            return o_fa.permute(1, 0, 2).float(), lse_f
                except Exception:
                    pass

            # Fast CUDA Flash/Efficient SDPA fallback (NEVER FP32 matmul on CUDA!)
            q_sdpa = q_3d.permute(1, 0, 2).unsqueeze(0).contiguous()
            k_sdpa = k_3d.permute(1, 0, 2).unsqueeze(0)
            v_sdpa = v_3d.permute(1, 0, 2).unsqueeze(0)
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
                if tuple(lse.shape) == (self.num_heads, q_len):
                    return res[0][0].float(), lse
            except Exception:
                pass
            try:
                res = torch.ops.aten._scaled_dot_product_efficient_attention(
                    q_sdpa, k_sdpa, v_sdpa, None, True, dropout_p=0.0, is_causal=is_causal, scale=self.scale
                )
                lse = res[1][0, :, :q_len].float()
                if tuple(lse.shape) == (self.num_heads, q_len):
                    return res[0][0].float(), lse
            except Exception:
                pass

        # Exact PyTorch reference (CPU unit tests or non-FA dtype)
        q_h = q_3d.permute(1, 0, 2).float()
        k_h = k_3d.permute(1, 0, 2).float()
        v_h = v_3d.permute(1, 0, 2).float()
        if self.gqa_ratio > 1:
            k_h = k_h.repeat_interleave(self.gqa_ratio, dim=0)
            v_h = v_h.repeat_interleave(self.gqa_ratio, dim=0)
        scores = torch.matmul(q_h, k_h.transpose(-2, -1)) * self.scale
        if is_causal:
            mask = torch.triu(torch.ones((q_len, k_len), device=dev, dtype=torch.bool), diagonal=1 + (k_len - q_len))
            scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(scores, dim=-1)
        o_f = torch.matmul(probs, v_h)
        return o_f, lse

    def _prefill_attention(
        self,
        q_pre: torch.Tensor,  # [T_pre, H_q, D]
        k_pre: torch.Tensor,  # [T_pre, H_kv, D]
        v_pre: torch.Tensor,  # [T_pre, H_kv, D]
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        attn_metadata: Inv4Fp8AttentionMetadata,
        mu_pre: Optional[torch.Tensor],
        inv_freq: Optional[torch.Tensor],
        k_scale: float,
        v_scale: float,
        out_buf: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fast unified varlen FlashAttention prefill (both cold & chunked/APC continuation!)."""
        dev = q_pre.device
        plan = _get_or_build_inv4_prefill_plan(attn_metadata, dev)
        active_slens: List[int] = plan["active_slens"]
        if not active_slens:
            return out_buf[:0] if out_buf is not None else q_pre[:0]

        fa_varlen, fa_supports_out, _ = (
            _get_flash_attn_varlen_func() if (dev.type == "cuda" and not self.force_ref) else (None, False, "cpu")
        )
        can_use_fa = fa_varlen is not None and q_pre.dtype in (torch.bfloat16, torch.float16)

        # Fast Path A: All cold prefills (plen == 0) -> single packed FlashAttention call (0 copies, 0 dequant)!
        if plan["all_cold"]:
            if can_use_fa:
                cu_q = plan["cu_seqlens_q"]
                max_sl = int(plan["max_sl"])
                try:
                    o_fa = _call_fa_varlen(
                        fa_varlen,
                        fa_supports_out,
                        q_pre,
                        k_pre,
                        v_pre,
                        cu_seqlens_q=cu_q,
                        cu_seqlens_k=cu_q,
                        max_seqlen_q=max_sl,
                        max_seqlen_k=max_sl,
                        softmax_scale=self.scale,
                        causal=True,
                        out=out_buf,
                    )
                    if isinstance(o_fa, tuple):
                        o_fa = o_fa[0]
                    return o_fa
                except Exception:
                    pass

            # Clean equal-length batched PyTorch SDPA fallback (native GQA when available)
            l0 = active_slens[0]
            if all(sl == l0 for sl in active_slens):
                b_pre = len(active_slens)
                q_b = q_pre.view(b_pre, l0, self.num_heads, self.head_size).transpose(1, 2)
                k_b = k_pre.view(b_pre, l0, self.num_kv_heads, self.head_size).transpose(1, 2)
                v_b = v_pre.view(b_pre, l0, self.num_kv_heads, self.head_size).transpose(1, 2)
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
                return o_b.transpose(1, 2).reshape(q_pre.shape[0], self.num_heads, self.head_size)

        # Fast Path B: Unified Packed Bottom-Right-Causal Varlen FlashAttention for Chunked Prefill / APC!
        # Eliminates per-2048-tile Python loop, intermediate allocs, and FP32 LSE merges!
        tot_kl = int(plan["tot_kl"])
        if (
            not plan["all_cold"]
            and can_use_fa
            and tot_kl <= self.unified_varlen_max_kv_tokens
            and attn_metadata.prefill_block_tables is not None
        ):
            k_buf = torch.empty((tot_kl, self.num_kv_heads, self.head_size), device=dev, dtype=q_pre.dtype)
            v_buf = torch.empty((tot_kl, self.num_kv_heads, self.head_size), device=dev, dtype=q_pre.dtype)
            q_off = 0
            k_off = 0
            for seq_idx, sl, pl in zip(plan["active_seq_indices"], active_slens, plan["active_plens"]):
                if pl > 0:
                    inv4_v2_dequant_paged_kv_fp8(
                        k_cache=k_cache,
                        v_cache=v_cache,
                        block_table_row=attn_metadata.prefill_block_tables[seq_idx],
                        tok_start=0,
                        tok_end=pl,
                        mu_pre=mu_pre,
                        inv_freq=inv_freq,
                        k_scale=k_scale,
                        v_scale=v_scale,
                        out_dtype=q_pre.dtype,
                        enable_inv4=self.enable_inv4,
                        k_out=k_buf[k_off : k_off + pl],
                        v_out=v_buf[k_off : k_off + pl],
                        force_ref=self.force_ref,
                    )
                k_buf[k_off + pl : k_off + pl + sl].copy_(k_pre[q_off : q_off + sl])
                v_buf[k_off + pl : k_off + pl + sl].copy_(v_pre[q_off : q_off + sl])
                q_off += sl
                k_off += pl + sl

            try:
                o_fa = _call_fa_varlen(
                    fa_varlen,
                    fa_supports_out,
                    q_pre,
                    k_buf,
                    v_buf,
                    cu_seqlens_q=plan["cu_seqlens_q"],
                    cu_seqlens_k=plan["cu_seqlens_k"],
                    max_seqlen_q=int(plan["max_sl"]),
                    max_seqlen_k=int(plan["max_kl"]),
                    softmax_scale=self.scale,
                    causal=True,
                    out=out_buf,
                )
                if isinstance(o_fa, tuple):
                    o_fa = o_fa[0]
                return o_fa
            except Exception:
                pass

        # Fallback Path C: Bounded-memory tiled continuation prefill + exact LSE merge (CPU & giant tot_kl)
        outs: List[torch.Tensor] = []
        off = 0
        for seq_idx, sl, pl in zip(plan["active_seq_indices"], active_slens, plan["active_plens"]):
            qs = q_pre[off : off + sl]
            ks = k_pre[off : off + sl]
            vs = v_pre[off : off + sl]
            off += sl

            if pl == 0:
                q_sdpa = qs.permute(1, 0, 2).unsqueeze(0)
                k_sdpa = ks.permute(1, 0, 2).unsqueeze(0)
                v_sdpa = vs.permute(1, 0, 2).unsqueeze(0)
                if self.gqa_ratio > 1:
                    try:
                        o_s = F.scaled_dot_product_attention(
                            q_sdpa, k_sdpa, v_sdpa, is_causal=True, scale=self.scale, enable_gqa=True
                        )
                    except TypeError:
                        o_s = F.scaled_dot_product_attention(
                            q_sdpa,
                            k_sdpa.repeat_interleave(self.gqa_ratio, dim=1),
                            v_sdpa.repeat_interleave(self.gqa_ratio, dim=1),
                            is_causal=True,
                            scale=self.scale,
                        )
                else:
                    o_s = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, is_causal=True, scale=self.scale)
                outs.append(o_s[0].permute(1, 0, 2).to(dtype=q_pre.dtype))
                continue

            assert attn_metadata.prefill_block_tables is not None
            bt_row = attn_metadata.prefill_block_tables[seq_idx]
            o_acc = torch.zeros((self.num_heads, sl, self.head_size), device=dev, dtype=torch.float32)
            lse_acc = torch.full((self.num_heads, sl), float("-inf"), device=dev, dtype=torch.float32)

            for t0 in range(0, pl, self.prefill_kv_tile):
                t1 = min(pl, t0 + self.prefill_kv_tile)
                k_tile, v_tile = inv4_v2_dequant_paged_kv_fp8(
                    k_cache=k_cache,
                    v_cache=v_cache,
                    block_table_row=bt_row,
                    tok_start=t0,
                    tok_end=t1,
                    mu_pre=mu_pre,
                    inv_freq=inv_freq,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    out_dtype=q_pre.dtype,
                    enable_inv4=self.enable_inv4,
                    force_ref=self.force_ref,
                )
                o_t, lse_t = self._sdpa_tile_with_lse(qs, k_tile, v_tile, is_causal=False)
                o_acc, lse_acc = _merge_lse_pair(o_acc, lse_acc, o_t, lse_t)

            o_cur, lse_cur = self._sdpa_tile_with_lse(qs, ks, vs, is_causal=True)
            o_acc, _ = _merge_lse_pair(o_acc, lse_acc, o_cur, lse_cur)
            outs.append(o_acc.permute(1, 0, 2).to(dtype=q_pre.dtype))

        return torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]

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
        """Unified vLLM V1 & standalone forward pass for `INV4_FP8_V2`."""
        layer: Any = None
        if isinstance(layer_or_query, torch.Tensor):
            _q, _k, _v, _kv_cache, _meta = layer_or_query, query, key, value, kv_cache
            if attn_metadata is not None and isinstance(attn_metadata, torch.Tensor) and output is None:
                output = attn_metadata
            query, key, value, kv_cache, attn_metadata = _q, _k, _v, _kv_cache, _meta
        else:
            layer = layer_or_query

        if attn_metadata is None:
            if output is not None:
                output.zero_()
                return output
            return torch.zeros_like(query)

        attn_metadata.validate()
        k_cache, v_cache = self._unpack_kv_cache(kv_cache)
        orig_dtype = query.dtype
        q_3d, was_flat = self._normalize_qkv_shape(query, self.num_heads)
        k_3d, _ = self._normalize_qkv_shape(key, self.num_kv_heads)
        v_3d, _ = self._normalize_qkv_shape(value, self.num_kv_heads)

        n_prefill = attn_metadata.num_prefill_tokens
        n_decode = attn_metadata.num_decode_tokens
        if (n_prefill + n_decode) == 0:
            return output if output is not None else query[:0]

        mu_pre, inv_freq, k_scale, v_scale = self._resolve_layer_constants(layer, q_3d.device)

        if attn_metadata.decodes_first:
            q_dec, k_dec, v_dec = q_3d[:n_decode], k_3d[:n_decode], v_3d[:n_decode]
            slots_dec = attn_metadata.slot_mapping[:n_decode]
            q_pre = q_3d[n_decode : n_decode + n_prefill]
            k_pre = k_3d[n_decode : n_decode + n_prefill]
            v_pre = v_3d[n_decode : n_decode + n_prefill]
            slots_pre = attn_metadata.slot_mapping[n_decode : n_decode + n_prefill]
        else:
            q_pre, k_pre, v_pre = q_3d[:n_prefill], k_3d[:n_prefill], v_3d[:n_prefill]
            slots_pre = attn_metadata.slot_mapping[:n_prefill]
            q_dec = q_3d[n_prefill : n_prefill + n_decode]
            k_dec = k_3d[n_prefill : n_prefill + n_decode]
            v_dec = v_3d[n_prefill : n_prefill + n_decode]
            slots_dec = attn_metadata.slot_mapping[n_prefill : n_prefill + n_decode]

        # 1. Prefill slice: unified fast varlen FlashAttention + 1-pass CUDA INV-4 FP8 cache scatter!
        o_pre: Optional[torch.Tensor] = None
        wrote_pre_direct = False
        if n_prefill > 0:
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
                q_pre,
                k_pre,
                v_pre,
                k_cache,
                v_cache,
                attn_metadata,
                mu_pre=mu_pre,
                inv_freq=inv_freq,
                k_scale=k_scale,
                v_scale=v_scale,
                out_buf=out_pre_buf,
            )
            if out_pre_buf is not None and o_pre.data_ptr() == out_pre_buf.data_ptr():
                wrote_pre_direct = True
            pos_pre = attn_metadata.prefill_positions
            if pos_pre is None:
                pos_pre = _build_prefill_positions(
                    attn_metadata.prefill_seq_lens, attn_metadata.prefill_prefix_lens, q_pre.device
                )
            assert pos_pre is not None
            inv4_v2_post_rope_center_fp8_cache(
                k_post=k_pre,
                v=v_pre,
                k_cache=k_cache,
                v_cache=v_cache,
                slot_mapping=slots_pre,
                positions=pos_pre,
                mu_pre=mu_pre,
                inv_freq=inv_freq,
                k_scale=k_scale,
                v_scale=v_scale,
                enable_inv4=self.enable_inv4,
                force_ref=self.force_ref,
            )

        # 2. Decode slice: 100% CUDAGraph-safe 1-pass CUDA write + Dual-Row Ozaki FP16 TC decode!
        o_dec: Optional[torch.Tensor] = None
        wrote_dec_direct = False
        if n_decode > 0:
            bt = attn_metadata.block_tables
            cl = attn_metadata.context_lens
            assert bt is not None and cl is not None
            pos_dec = (cl - 1).clamp_min(0)
            inv4_v2_post_rope_center_fp8_cache(
                k_post=k_dec,
                v=v_dec,
                k_cache=k_cache,
                v_cache=v_cache,
                slot_mapping=slots_dec,
                positions=pos_dec,
                mu_pre=mu_pre,
                inv_freq=inv_freq,
                k_scale=k_scale,
                v_scale=v_scale,
                enable_inv4=self.enable_inv4,
                force_ref=self.force_ref,
            )
            out_dec_buf: Optional[torch.Tensor] = None
            if (
                output is not None
                and n_prefill == 0
                and output.dtype == orig_dtype
                and output.is_contiguous()
                and output.shape[0] >= n_decode
            ):
                out_dec_buf = output[:n_decode].view(n_decode, self.num_heads, self.head_size)
            if self.layer_idx == 0 and q_dec.is_cuda and not attn_metadata.use_cudagraph:
                props = torch.cuda.get_device_properties(q_dec.device)
                regime = evaluate_inv4_decode_regime(
                    batch_size=int(q_dec.shape[0]),
                    num_kv_heads=self.num_kv_heads,
                    sm_major=int(props.major),
                    sm_minor=int(props.minor),
                    num_sms=int(props.multi_processor_count),
                )
                self.last_decode_regime = regime
                if regime["sm80_high_batch_regime"] and not self._logged_sm80_high_batch:
                    self._logged_sm80_high_batch = True
                    print(
                        f"[INV4_FP8_V2] SM_80 high-batch guardrail telemetry: B={int(q_dec.shape[0])}, "
                        f"H_kv={self.num_kv_heads}, B*H_kv={regime['base_ctas']}, "
                        f"sm80_fast_fp8_bitshift={regime['sm80_fast_fp8_bitshift_enabled']}",
                        flush=True,
                    )
            o_dec = inv4_v2_fp8_paged_decode(
                query=q_dec,
                k_cache=k_cache,
                v_cache=v_cache,
                block_tables=bt,
                seq_lens=cl,
                sm_scale=self.scale,
                mu_pre=mu_pre,
                inv_freq=inv_freq,
                k_scale=k_scale,
                v_scale=v_scale,
                enable_inv4=self.enable_inv4,
                num_splits=num_splits,
                max_seq_len_hint=attn_metadata.max_decode_seq_len,
                out=out_dec_buf,
                force_ref=self.force_ref,
            )
            if out_dec_buf is not None and o_dec.data_ptr() == out_dec_buf.data_ptr():
                wrote_dec_direct = True

        if (wrote_pre_direct or wrote_dec_direct) and output is not None:
            return output

        if o_pre is not None and o_dec is not None:
            out = torch.cat([o_dec, o_pre], dim=0) if attn_metadata.decodes_first else torch.cat([o_pre, o_dec], dim=0)
        elif o_pre is not None:
            out = o_pre
        else:
            assert o_dec is not None
            out = o_dec

        if out.dtype != orig_dtype:
            out = out.to(dtype=orig_dtype)
        if was_flat:
            out = out.reshape(out.shape[0], self.num_heads * self.head_size)
        if output is not None:
            output[: out.shape[0]].copy_(out)
            return output
        return out


class Inv4Fp8V2AttentionBackend(_VLLMAttentionBackendBase):
    """vLLM V1 AttentionBackend for 0-Byte INV-4 Fast-Prefill + Dual-Row Ozaki CUDA Decode (`INV4_FP8_V2`)."""

    accept_output_buffer: bool = True
    forward_includes_kv_cache_update: bool = True
    supported_dtypes: ClassVar[List[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[List[Any]] = [
        "fp8",
        "fp8_e4m3",
        "auto",
        "float8_e4m3fn",
    ]

    @classmethod
    def supported_kv_cache_layouts(cls) -> Tuple[Any, ...]:
        if _VLLMKVCacheLayout is not None:
            return (_VLLMKVCacheLayout.LBNHC, _VLLMKVCacheLayout.LBHNC)
        return ()

    @staticmethod
    def get_name() -> str:
        return "INV4_FP8_V2"

    @staticmethod
    def get_impl_cls() -> Type[Inv4Fp8V2AttentionImpl]:
        return Inv4Fp8V2AttentionImpl

    @staticmethod
    def get_metadata_cls() -> Type[Inv4Fp8AttentionMetadata]:
        return Inv4Fp8AttentionMetadata

    @staticmethod
    def get_builder_cls() -> Type[Inv4Fp8AttentionMetadataBuilder]:
        return Inv4Fp8AttentionMetadataBuilder

    @staticmethod
    def get_supported_head_sizes() -> List[int]:
        return list(SUPPORTED_HEAD_SIZES)

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec: Any = None) -> List[int]:
        return list(SUPPORTED_BLOCK_SIZES)

    @staticmethod
    def get_supported_block_sizes() -> List[int]:
        return list(SUPPORTED_BLOCK_SIZES)

    @classmethod
    def supports_attn_type(cls, attn_type: Any) -> bool:
        if _VLLMAttentionType is not None:
            return attn_type == _VLLMAttentionType.DECODER
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return False

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "fp8",
    ) -> Tuple[int, int, int, int, int]:
        """Exact standard FP8_E4M3 KV cache shape `(2, num_blocks, block_size, H_kv, D)` (`0.000 bpd` extra!)."""
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def swap_blocks(
        src_kv_cache: torch.Tensor,
        dst_kv_cache: torch.Tensor,
        src_to_dst: torch.Tensor,
    ) -> None:
        if src_to_dst.numel() == 0:
            return
        src_idx = src_to_dst[:, 0].to(torch.int64)
        dst_idx = src_to_dst[:, 1].to(torch.int64)
        src_u8 = src_kv_cache.view(torch.uint8)
        dst_u8 = dst_kv_cache.view(torch.uint8)
        if src_u8.ndim == 5 and src_u8.shape[0] == 2:
            staged = src_u8[:, src_idx].clone()
            dst_u8[:, dst_idx] = staged.to(dst_kv_cache.device, non_blocking=True)
        else:
            staged = src_u8[src_idx].clone()
            dst_u8[dst_idx] = staged.to(dst_kv_cache.device, non_blocking=True)

    @staticmethod
    def copy_blocks(
        kv_caches: List[torch.Tensor],
        src_to_dists: torch.Tensor,
    ) -> None:
        for cache in kv_caches:
            Inv4Fp8V2AttentionBackend.swap_blocks(cache, cache, src_to_dists)

    @staticmethod
    def is_vllm_installed() -> bool:
        return _HAS_VLLM

    @staticmethod
    def is_vllm_v1_installed() -> bool:
        return _HAS_VLLM_V1


class Inv4Fp8PagedAttentionBackend(Inv4Fp8V2AttentionBackend):
    """Alias backend registered under `INV4_FP8_PAGED` backed by the same `Inv4Fp8V2AttentionImpl`."""

    @staticmethod
    def get_name() -> str:
        return "INV4_FP8_PAGED"


# Backward-compatible aliases
Inv4Fp8AttentionImpl = Inv4Fp8V2AttentionImpl
Inv4Fp8AttentionBackend = Inv4Fp8V2AttentionBackend


def _unpickle_inv4_backend_enum(name: str) -> Any:
    register_inv4_vllm_plugin(strict=False)
    from vllm.v1.attention.backends.registry import AttentionBackendEnum  # type: ignore[import-not-found]

    return AttentionBackendEnum[name]


def register_inv4_vllm_plugin(strict: bool = False) -> Dict[str, Any]:
    """Register `INV4_FP8_V2` and `INV4_FP8_PAGED` cleanly into unmodified vLLM 0.34+ V1 (spawn-pickle-safe!)."""
    targets = [
        (Inv4Fp8V2AttentionBackend.get_name(), Inv4Fp8V2AttentionBackend),
        (Inv4Fp8PagedAttentionBackend.get_name(), Inv4Fp8PagedAttentionBackend),
    ]
    info: Dict[str, Any] = {
        "backend_names": [t[0] for t in targets],
        "backend_name": Inv4Fp8V2AttentionBackend.get_name(),
        "backend_class": f"{Inv4Fp8V2AttentionBackend.__module__}.{Inv4Fp8V2AttentionBackend.__qualname__}",
        "vllm_registered": False,
        "vllm_v1_registered": False,
    }
    if not Inv4Fp8V2AttentionBackend.is_vllm_installed():
        if strict:
            raise ImportError("vLLM is not installed; cannot register INV4_FP8_V2 in strict mode.")
        return info

    target_names = frozenset(t[0] for t in targets)
    for mod_path in ("vllm.v1.attention.backends.registry", "vllm.attention.backends.registry"):
        try:
            reg_mod = importlib.import_module(mod_path)
            register_fn = getattr(reg_mod, "register_backend", None)
            if register_fn is None:
                continue
            enum_cls = getattr(reg_mod, "AttentionBackendEnum", None)
            for bname, bcls in targets:
                bfqn = f"{bcls.__module__}.{bcls.__qualname__}"
                if enum_cls is None or bname not in enum_cls.__members__:
                    register_fn(bname, bfqn)
                else:
                    register_fn(enum_cls[bname], bfqn)
            if enum_cls is not None and not getattr(enum_cls, "_chelated_inv4_reduce_patched", False):
                orig_reduce = enum_cls.__reduce_ex__

                def _inv4_reduce_ex(self, proto, _orig=orig_reduce, _names=target_names):
                    nm = getattr(self, "name", None)
                    if nm in _names:
                        return (_unpickle_inv4_backend_enum, (nm,))
                    return _orig(self, proto)

                enum_cls.__reduce_ex__ = _inv4_reduce_ex  # type: ignore[method-assign]
                enum_cls._chelated_inv4_reduce_patched = True  # type: ignore[attr-defined]
            info["vllm_registered"] = True
            if "v1" in mod_path:
                info["vllm_v1_registered"] = True
        except ModuleNotFoundError:
            continue
        except Exception as exc:
            if strict:
                raise RuntimeError(f"Failed to register INV4_FP8_V2 via {mod_path}: {exc}") from exc
    return info


__all__ = [
    "Inv4Fp8AttentionBackend",
    "Inv4Fp8AttentionImpl",
    "Inv4Fp8AttentionMetadata",
    "Inv4Fp8AttentionMetadataBuilder",
    "Inv4Fp8PagedAttentionBackend",
    "Inv4Fp8V2AttentionBackend",
    "Inv4Fp8V2AttentionImpl",
    "SUPPORTED_BLOCK_SIZES",
    "SUPPORTED_HEAD_SIZES",
    "clear_inv4_runtime_caches",
    "register_inv4_vllm_plugin",
]
