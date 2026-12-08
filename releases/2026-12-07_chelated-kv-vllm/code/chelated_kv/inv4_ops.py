"""Native CUDA C++ & CPU-Reference Operations for 0-Byte INV-4 RoPE(mu_pre, pos) + FP8_E4M3 KV Cache (`chelated_kv>=1.0.0`).

Implements Dual-Row Ozaki FP16 Tensor-Core CUDA C++ `INV-4` kernels (`chelated_kv._inv4_v2_cuda`)
into a first-class, zero-JIT (`no-nvcc` wheel-safe), zero-Triton-dependency module supporting:
  1. `inv4_v2_post_rope_center_fp8_cache`: 1-pass `(K_post - RoPE(mu_pre, pos)) -> FP8_E4M3` + `V -> FP8_E4M3` scatter.
  2. `inv4_v2_dequant_paged_kv_fp8`: 1-pass paged FP8 -> BF16/FP16 dequant + exact `+ RoPE(mu_pre, pos)` directly into
     target slice views (zero intermediate buffer copy for unified varlen FlashAttention fast prefill!).
  3. `inv4_v2_fp8_paged_decode`: Split-K Dual-Row Ozaki FP16 Tensor-Core paged decode (`<= 3e-4` FP32 logit diff
     even on `+/-415` Qwen2.5 DC outliers, `0 B` spills across `sm_80..sm_120`).
  4. `inv4_v2_fp8_paged_logits_verify`: Diagnostic logit verification kernel.
  5. Disjoint `<= 4K`-token calibration & persistence (`calibrate_mu_pre_disjoint`, `save_inv4_calibration`,
     `load_inv4_calibration`) storing only a static `28 KiB` FP16 constant (`0.000 bpd` extra KV metadata!).
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.cpp_extension import _get_build_directory, load as load_cpp_ext

FP8_E4M3_MAX: float = 448.0
EXPERIMENTAL_SM120_ENV_VAR: str = "CHELATED_INV4_ENABLE_EXPERIMENTAL_SM120"
DC_SPLIT_MAG_THRESHOLD: float = 150.0
SM80_HIGH_BATCH_CTA_MULTIPLIER: int = 2

_INV4_V2_EXT: Any = None
_INV4_V2_EXT_TRIED: bool = False
_INV4_ROPE_TABLE_CACHE: Dict[
    Tuple[int, int, int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
] = {}
_INV4_SPLIT_SCRATCH_CACHE: Dict[Tuple[int, int, int, int, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def load_inv4_v2_cuda_ext(verbose: bool = False, allow_build: bool = True) -> Any:
    """Load AOT wheel extension `chelated_kv._inv4_v2_cuda` (zero JIT in `no-nvcc` installs!)."""
    global _INV4_V2_EXT, _INV4_V2_EXT_TRIED
    if _INV4_V2_EXT is not None:
        return _INV4_V2_EXT

    # 1. Fast-path: load AOT-compiled multi-arch wheel extension
    try:
        from chelated_kv import _inv4_v2_cuda as aot_mod  # type: ignore[attr-defined]

        _INV4_V2_EXT = aot_mod
        return _INV4_V2_EXT
    except ImportError:
        try:
            import _inv4_v2_cuda as aot_mod  # type: ignore[import-not-found]

            _INV4_V2_EXT = aot_mod
            return _INV4_V2_EXT
        except ImportError:
            pass

    # Optional explicit shared-object override
    so_env = os.environ.get("CHELATED_INV4_V2_SO_PATH", "").strip()
    if so_env and Path(so_env).is_file():
        spec = importlib.util.spec_from_file_location("_inv4_v2_cuda", so_env)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _INV4_V2_EXT = mod
            return _INV4_V2_EXT

    if not torch.cuda.is_available():
        return None
    if _INV4_V2_EXT_TRIED and not allow_build:
        return None
    _INV4_V2_EXT_TRIED = True

    mod_name = "chelated_inv4_v2_cuda_v1"
    bdir = Path(_get_build_directory(mod_name, verbose=False))
    for ext_suf in (".pyd", ".so"):
        cand = bdir / f"{mod_name}{ext_suf}"
        if cand.exists():
            spec = importlib.util.spec_from_file_location(mod_name, str(cand))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _INV4_V2_EXT = mod
                return _INV4_V2_EXT

    if not allow_build:
        return None

    src = Path(__file__).resolve().parent / "csrc" / "inv4_v2_cuda.cu"
    torch_ver_parts = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2] if p.isdigit())
    cpp_std = "c++20" if torch_ver_parts >= (2, 10) else "c++17"
    # Note: omit --use_fast_math to keep Ozaki Hi+Lo FP16 split IEEE-exact!
    extra_cuda = ["-O3", f"-std={cpp_std}"]
    if os.name != "nt":
        extra_cuda.extend(["--expt-relaxed-constexpr", "-Xcompiler", "-fPIC"])
    extra_cxx = ["-O3", f"-std={cpp_std}"] if os.name != "nt" else ["/O2", f"/std:{cpp_std}"]
    try:
        _INV4_V2_EXT = load_cpp_ext(
            name=mod_name,
            sources=[str(src)],
            extra_cuda_cflags=extra_cuda,
            extra_cflags=extra_cxx,
            verbose=verbose,
        )
    except Exception:
        if verbose:
            raise
        return None
    return _INV4_V2_EXT


def make_rope_inv_freq(
    head_dim: int,
    rope_theta: float = 1_000_000.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Compute exact standard NeoX RoPE inverse frequencies `[head_dim // 2]` in FP32."""
    half = head_dim // 2
    arange = torch.arange(0, half, device=device, dtype=torch.float64)
    inv_freq = 1.0 / (float(rope_theta) ** (2.0 * arange / float(head_dim)))
    return inv_freq.to(dtype=torch.float32)


def get_model_rope_inv_freq(model: Any, head_dim: int, device: torch.device) -> Tuple[torch.Tensor, float]:
    """Extract exact `inv_freq` `[D//2]` fp32 and `rope_theta` directly from a HuggingFace model."""
    cfg = model.config
    rs = getattr(cfg, "rope_scaling", None) or {}
    rp = getattr(cfg, "rope_parameters", None) or {}
    raw_theta = (
        getattr(cfg, "rope_theta", None)
        or (rs.get("rope_theta") if isinstance(rs, dict) else None)
        or (rp.get("rope_theta") if isinstance(rp, dict) else None)
        or 10000.0
    )
    theta = float(raw_theta)
    rot_candidates = [getattr(getattr(model, "model", None), "rotary_emb", None)]
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is not None and len(layers) > 0:
        sa0 = getattr(layers[0], "self_attn", None)
        if sa0 is not None:
            rot_candidates.append(getattr(sa0, "rotary_emb", None))
    for rot in rot_candidates:
        if rot is not None and hasattr(rot, "inv_freq") and rot.inv_freq is not None:
            inv_f = rot.inv_freq.detach().to(device=device, dtype=torch.float32).contiguous()
            if int(inv_f.numel()) == head_dim // 2:
                return inv_f, theta
    return make_rope_inv_freq(head_dim=head_dim, rope_theta=theta, device=device), theta


def apply_rope_neox_fp32(
    x: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply exact NeoX split-half RoPE (or inverse RoPE) in FP32 (FP64 angle reduction)."""
    x32 = x.to(torch.float32)
    head_dim = int(x32.shape[-1])
    half = head_dim // 2
    inv_f = inv_freq.to(device=x32.device, dtype=torch.float64)
    pos_f = positions.to(device=x32.device, dtype=torch.float64)

    angles = pos_f.unsqueeze(-1) * inv_f.unsqueeze(0)
    cos_v = torch.cos(angles).to(torch.float32)
    sin_v = torch.sin(angles).to(torch.float32)

    if x32.ndim == 3 and int(x32.shape[0]) == int(pos_f.shape[0]) and int(x32.shape[1]) != int(pos_f.shape[0]):
        c = cos_v.unsqueeze(1)
        s = sin_v.unsqueeze(1)
    else:
        while x32.ndim > cos_v.ndim:
            cos_v = cos_v.unsqueeze(0)
            sin_v = sin_v.unsqueeze(0)
        c = cos_v
        s = sin_v

    x0 = x32[..., :half]
    x1 = x32[..., half:]
    if not inverse:
        y0 = x0 * c - x1 * s
        y1 = x1 * c + x0 * s
    else:
        y0 = x0 * c + x1 * s
        y1 = x1 * c - x0 * s
    return torch.cat([y0, y1], dim=-1)


def compute_inv4_query_fold_bias_fp32(
    q_bhd: torch.Tensor,
    mu_pre_hd: torch.Tensor,
    positions_1d: torch.Tensor,
    inv_freq: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """Compute exact 0-byte query-folded logit bias `<q, RoPE(mu_pre, s)> * sm_scale` in FP32."""
    bsz, n_q, head_dim = q_bhd.shape
    n_kv = int(mu_pre_hd.shape[0])
    if n_q % n_kv != 0:
        raise ValueError(f"n_q={n_q} must be divisible by n_kv={n_kv}")
    gqa = n_q // n_kv
    half = head_dim // 2

    q32 = q_bhd.to(torch.float32).view(bsz, n_kv, gqa, head_dim)
    mu32 = mu_pre_hd.to(device=q_bhd.device, dtype=torch.float32).view(1, n_kv, 1, head_dim)
    q0, q1 = q32[..., :half], q32[..., half:]
    m0, m1 = mu32[..., :half], mu32[..., half:]

    a_coeff = (q0 * m0 + q1 * m1) * float(sm_scale)
    b_coeff = (q1 * m0 - q0 * m1) * float(sm_scale)

    angles = positions_1d.to(device=q_bhd.device, dtype=torch.float64).unsqueeze(-1) * inv_freq.to(
        device=q_bhd.device, dtype=torch.float64
    ).unsqueeze(0)
    cos_t = torch.cos(angles).to(torch.float32).transpose(0, 1)
    sin_t = torch.sin(angles).to(torch.float32).transpose(0, 1)

    bias = torch.matmul(a_coeff, cos_t) + torch.matmul(b_coeff, sin_t)
    return bias.reshape(bsz, n_q, int(positions_1d.shape[0]))


def _resolve_experimental_sm120_flag(allow_experimental_sm120: Optional[bool] = None) -> bool:
    if allow_experimental_sm120 is not None:
        return bool(allow_experimental_sm120)
    return os.environ.get(EXPERIMENTAL_SM120_ENV_VAR, "0").strip().lower() in ("1", "true", "yes")


def evaluate_inv4_decode_regime(
    *,
    batch_size: int,
    num_kv_heads: int,
    sm_major: int,
    sm_minor: int,
    num_sms: int,
    allow_experimental_sm120: Optional[bool] = None,
) -> Dict[str, Any]:
    """Evaluate architecture dispatch & SM_80 high-batch guardrail telemetry (CPU & GPU deterministic).

    Guarantees:
      - `sm120_fast_ozaki` is NEVER selected on SM_80/SM_86/SM_89/SM_90/SM_100, even if requested.
      - On SM_120, `sm120_fast_ozaki` requires explicit opt-in (`allow_experimental_sm120=True` or
        `CHELATED_INV4_ENABLE_EXPERIMENTAL_SM120=1`) and is explicitly marked experimental /
        non-qualified (`experimental_sm120_qualified=False`).
      - On SM_80/SM_86 (`A100`/Ampere, no native hardware FP8 cvt), flags the high-batch L2-compute-bound
        regime (`batch_size * num_kv_heads >= 2 * num_sms`) where `router.py` outlier-magnitude bypass
        (`< 50.0`) or native FP8 should be preferred when `max|mu_pre| < 50.0`.
    """
    exp_req = _resolve_experimental_sm120_flag(allow_experimental_sm120)
    is_sm120 = int(sm_major) == 12
    exp_active = bool(exp_req and is_sm120)
    is_ampere_no_hw_fp8 = int(sm_major) == 8 and int(sm_minor) < 9
    base_ctas = max(1, int(batch_size) * int(num_kv_heads))
    sm80_high_batch = bool(is_ampere_no_hw_fp8 and base_ctas >= max(1, int(num_sms)) * SM80_HIGH_BATCH_CTA_MULTIPLIER)

    warnings: List[str] = []
    if exp_req and not is_sm120:
        warnings.append(
            f"Experimental SM_120 sm120_fast_ozaki requested on sm_{sm_major}{sm_minor}; "
            "rejected by dispatch guard -> using default strict-parity strict_parity_ozaki."
        )
    if exp_active:
        warnings.append(
            "Experimental SM_120 sm120_fast_ozaki active (EXPLICIT OPT-IN): non-qualified for Blackwell decode parity claims."
        )
    if sm80_high_batch:
        warnings.append(
            f"SM_80/SM_86 high-batch regime detected (B*H_kv={base_ctas} >= 2*SMs={2 * int(num_sms)}): "
            "using branchless bit-shift FP8->FP16x2 + single-split decode; bypass to stock FlashInfer FP8 "
            "via router.py when max|mu_pre| < 50.0."
        )

    return {
        "compute_capability": f"sm_{int(sm_major)}{int(sm_minor)}",
        "sm_major": int(sm_major),
        "sm_minor": int(sm_minor),
        "num_sms": int(num_sms),
        "kernel_family": "sm120_fast_ozaki" if exp_active else "strict_parity_ozaki",
        "experimental_sm120_requested": exp_req,
        "experimental_sm120_active": exp_active,
        "experimental_sm120_qualified": False,
        "sm80_fast_fp8_bitshift_enabled": is_ampere_no_hw_fp8,
        "sm80_high_batch_regime": sm80_high_batch,
        "base_ctas": base_ctas,
        "dc_split_mag_threshold": DC_SPLIT_MAG_THRESHOLD,
        "warnings": warnings,
    }


def inv4_v2_dispatch_info(
    allow_experimental_sm120: Optional[bool] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Return runtime `cudaFuncGetAttributes` dispatch proof (or structured CPU descriptor when no CUDA)."""
    exp_req = _resolve_experimental_sm120_flag(allow_experimental_sm120)
    if not torch.cuda.is_available() or (device is not None and device.type != "cuda"):
        return {
            "cuda_available": False,
            "kernel_family": "cpu_reference",
            "stage1_symbol": "inv4_paged_decode_reference",
            "experimental_sm120_requested": exp_req,
            "experimental_sm120_active": False,
            "experimental_sm120_qualified": False,
            "dc_split_mag_threshold": DC_SPLIT_MAG_THRESHOLD,
        }
    ext = load_inv4_v2_cuda_ext(allow_build=False)
    if ext is None:
        return {
            "cuda_available": True,
            "extension_loaded": False,
            "kernel_family": "cpu_reference",
            "stage1_symbol": "inv4_paged_decode_reference",
            "experimental_sm120_requested": exp_req,
            "experimental_sm120_active": False,
            "experimental_sm120_qualified": False,
            "dc_split_mag_threshold": DC_SPLIT_MAG_THRESHOLD,
        }
    if hasattr(ext, "inv4_v2_dispatch_info"):
        try:
            raw = dict(ext.inv4_v2_dispatch_info(exp_req))
        except TypeError:
            raw = dict(ext.inv4_v2_dispatch_info())
        raw["cuda_available"] = True
        raw["extension_loaded"] = True
        return raw
    dev = device or torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(dev)
    return {
        "cuda_available": True,
        "extension_loaded": True,
        "kernel_family": "legacy_0p6_inv4_v2",
        "stage1_symbol": "inv4_v2_fp8_paged_decode_stage1_kernel",
        "experimental_sm120_requested": exp_req,
        "experimental_sm120_active": False,
        "experimental_sm120_qualified": False,
        "device_name": str(props.name),
        "compute_capability": f"sm_{props.major}{props.minor}",
        "sm_major": int(props.major),
        "sm_minor": int(props.minor),
        "sm_count": int(props.multi_processor_count),
    }


def batched_kv_scatter_u8(
    dst_ptrs: torch.Tensor,
    src_ptrs: torch.Tensor,
    row_bytes_per_plane: torch.Tensor,
    dst_block_ids: torch.Tensor,
    stream_ptr: int = 0,
) -> bool:
    """Launch single batched CUDA KV block scatter across all planes; returns False if CUDA ext unavailable."""
    if not dst_ptrs.is_cuda or int(dst_ptrs.numel()) == 0 or int(dst_block_ids.numel()) == 0:
        return False
    ext = load_inv4_v2_cuda_ext(allow_build=False)
    if ext is None or not hasattr(ext, "batched_kv_scatter_u8"):
        return False
    ext.batched_kv_scatter_u8(dst_ptrs, src_ptrs, row_bytes_per_plane, dst_block_ids, int(stream_ptr))
    return True


def pick_inv4_num_splits(
    batch_size: int,
    num_kv_heads: int,
    max_seq_len: int,
    block_size: int,
    num_sms: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> int:
    """Choose Split-K partition count targeting `>= 2 * num_sms` CTAs while keeping per-split work >= 2 blocks."""
    if max_seq_len <= 0:
        return 1
    if num_sms is None:
        if device is not None and device.type == "cuda" and torch.cuda.is_available():
            num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
        else:
            num_sms = 58
    total_blks = max(1, (max_seq_len + block_size - 1) // block_size)
    max_useful = max(1, min(64, total_blks // 2 if total_blks >= 4 else total_blks))
    base_ctas = max(1, batch_size * num_kv_heads)
    target_ctas = max(int(num_sms) * 2, 116)
    want = (target_ctas + base_ctas - 1) // base_ctas
    splits = 1
    while splits < want and splits < max_useful:
        splits *= 2
    return max(1, min(splits, max_useful))


def get_rope_block_tables_v2(
    inv_freq: torch.Tensor,
    block_size: int = 16,
    min_positions: int = 131072,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP64->FP32 exact block-start and within-block delta cos/sin tables (4 MiB L2-resident)."""
    max_pos = max(131072, int(min_positions))
    max_blks = (max_pos + block_size - 1) // block_size
    dev = inv_freq.device
    dev_idx = -1 if dev.type == "cpu" else int(dev.index or 0)
    key = (dev_idx, int(inv_freq.data_ptr()), int(block_size), int(max_blks))
    cached = _INV4_ROPE_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    inv_f64 = inv_freq.detach().to(device=dev, dtype=torch.float64)
    blk_starts = (torch.arange(max_blks, device=dev, dtype=torch.float64) * float(block_size)).unsqueeze(-1)
    blk_ang = blk_starts * inv_f64.unsqueeze(0)
    blk_cos = torch.cos(blk_ang).to(torch.float32).contiguous()
    blk_sin = torch.sin(blk_ang).to(torch.float32).contiguous()

    deltas = torch.arange(block_size, device=dev, dtype=torch.float64).unsqueeze(-1)
    d_ang = deltas * inv_f64.unsqueeze(0)
    del_cos = torch.cos(d_ang).to(torch.float32).contiguous()
    del_sin = torch.sin(d_ang).to(torch.float32).contiguous()

    val = (blk_cos, blk_sin, del_cos, del_sin)
    if len(_INV4_ROPE_TABLE_CACHE) >= 16:
        _INV4_ROPE_TABLE_CACHE.pop(next(iter(_INV4_ROPE_TABLE_CACHE)))
    _INV4_ROPE_TABLE_CACHE[key] = val
    return val


def get_split_scratch_v2(
    device: torch.device,
    bsz: int,
    n_kv: int,
    gqa: int,
    num_splits: int,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """CUDAGraph-safe static scratch cache for Split-K `(Mid_O, Mid_LSE)`."""
    dev_idx = -1 if device.type == "cpu" else int(device.index or 0)
    key = (dev_idx, bsz, n_kv, gqa, num_splits, head_dim)
    buf = _INV4_SPLIT_SCRATCH_CACHE.get(key)
    if buf is None:
        mid_o = torch.empty((bsz, n_kv, gqa, num_splits, head_dim), device=device, dtype=torch.float32)
        mid_lse = torch.empty((bsz, n_kv, gqa, num_splits), device=device, dtype=torch.float32)
        buf = (mid_o, mid_lse)
        if len(_INV4_SPLIT_SCRATCH_CACHE) >= 32:
            _INV4_SPLIT_SCRATCH_CACHE.pop(next(iter(_INV4_SPLIT_SCRATCH_CACHE)))
        _INV4_SPLIT_SCRATCH_CACHE[key] = buf
    return buf


def inv4_paged_decode_reference(
    query: torch.Tensor,
    k_cache_fp8: torch.Tensor,
    v_cache_fp8: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
    mu_pre: Optional[torch.Tensor] = None,
    inv_freq: Optional[torch.Tensor] = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    return_logits: bool = False,
) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
    """Exact FP64/FP32 reference for paged FP8 decode with optional 0-byte INV-4 RoPE(mu_pre, pos) restoration."""
    bsz, n_q, head_dim = query.shape
    block_size = int(k_cache_fp8.shape[1])
    n_kv = int(k_cache_fp8.shape[2])
    gqa = n_q // n_kv
    device = query.device

    out = torch.zeros((bsz, n_q, head_dim), device=device, dtype=torch.float32)
    logits_list: Optional[List[torch.Tensor]] = [] if return_logits else None

    for b in range(bsz):
        sl = int(seq_lens[b].item())
        if sl <= 0:
            if logits_list is not None:
                logits_list.append(torch.empty((n_q, 0), device=device, dtype=torch.float32))
            continue
        pos = torch.arange(sl, device=device, dtype=torch.int64)
        blk_idx = pos // block_size
        blk_off = pos % block_size
        phys_blks = block_tables[b, blk_idx].to(torch.int64)

        k_r = (
            k_cache_fp8.view(torch.uint8)[phys_blks, blk_off].view(torch.float8_e4m3fn).to(torch.float32)
            * float(k_scale)
        )
        v_r = (
            v_cache_fp8.view(torch.uint8)[phys_blks, blk_off].view(torch.float8_e4m3fn).to(torch.float32)
            * float(v_scale)
        )

        if mu_pre is not None and inv_freq is not None:
            mu_exp = mu_pre.to(device=device, dtype=torch.float32).unsqueeze(0).expand(sl, -1, -1)
            mu_rot = apply_rope_neox_fp32(mu_exp, pos, inv_freq, inverse=False)
            k_eff = k_r + mu_rot
        else:
            k_eff = k_r

        q_b = query[b].to(torch.float64).view(n_kv, gqa, head_dim)
        k_h = k_eff.to(torch.float64).permute(1, 0, 2)
        v_h = v_r.to(torch.float64).permute(1, 0, 2)
        scores = (torch.matmul(q_b, k_h.transpose(-2, -1)) * float(sm_scale)).to(torch.float32)
        if logits_list is not None:
            logits_list.append(scores.reshape(n_q, sl))
        probs = torch.softmax(scores.to(torch.float64), dim=-1)
        o_b = torch.matmul(probs, v_h).to(torch.float32)
        out[b] = o_b.reshape(n_q, head_dim)

    return out.to(dtype=query.dtype), logits_list


def inv4_v2_post_rope_center_fp8_cache(
    k_post: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    mu_pre: Optional[torch.Tensor] = None,
    inv_freq: Optional[torch.Tensor] = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    enable_inv4: bool = True,
    force_ref: bool = False,
) -> None:
    """1-pass `(K_post - RoPE(mu_pre, pos)) -> FP8_E4M3` + `V -> FP8_E4M3` paged cache scatter."""
    if k_post.shape[0] == 0:
        return
    n_kv = int(k_post.shape[1])
    head_dim = int(k_post.shape[2])
    block_size = int(k_cache.shape[1])
    use_inv4 = bool(enable_inv4 and mu_pre is not None and inv_freq is not None)

    ext = None
    if (
        not force_ref
        and k_post.is_cuda
        and head_dim == 128
        and k_post.dtype in (torch.bfloat16, torch.float16)
        and k_cache.stride(3) == 1
        and v_cache.stride(3) == 1
    ):
        ext = load_inv4_v2_cuda_ext()

    if ext is not None:
        mu_t = mu_pre if mu_pre is not None else torch.empty((n_kv, head_dim), device=k_post.device, dtype=torch.float32)
        if use_inv4 and inv_freq is not None:
            blk_cos, blk_sin, del_cos, del_sin = get_rope_block_tables_v2(inv_freq, 16)
        else:
            blk_cos = torch.empty((1, head_dim // 2), device=k_post.device, dtype=torch.float32)
            blk_sin = del_cos = del_sin = blk_cos
        ext.inv4_v2_post_rope_center_fp8_cache(
            k_post,
            v,
            k_cache.view(torch.uint8),
            v_cache.view(torch.uint8),
            slot_mapping.to(torch.int64),
            positions.to(torch.int32),
            mu_t,
            blk_cos,
            blk_sin,
            del_cos,
            del_sin,
            1.0 / float(k_scale),
            1.0 / float(v_scale),
            use_inv4,
        )
        return

    # Exact CPU / general-head-dim PyTorch reference
    valid = slot_mapping >= 0
    if not bool(valid.any().item()):
        return
    slots = slot_mapping[valid].to(torch.int64)
    pos = positions[valid].to(torch.int64)
    phys_blks = slots // block_size
    blk_offs = slots % block_size

    k_val = k_post[valid].to(torch.float32)
    if use_inv4 and mu_pre is not None and inv_freq is not None:
        mu_exp = mu_pre.to(device=k_post.device, dtype=torch.float32).unsqueeze(0).expand(k_val.shape[0], -1, -1)
        mu_rot = apply_rope_neox_fp32(mu_exp, pos, inv_freq, inverse=False)
        k_val = k_val - mu_rot

    k_q = (k_val / float(k_scale)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    v_q = (v[valid].to(torch.float32) / float(v_scale)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    k_cache.view(torch.uint8)[phys_blks, blk_offs] = k_q.view(torch.uint8)
    v_cache.view(torch.uint8)[phys_blks, blk_offs] = v_q.view(torch.uint8)


def inv4_v2_dequant_paged_kv_fp8(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    tok_start: int,
    tok_end: int,
    mu_pre: Optional[torch.Tensor] = None,
    inv_freq: Optional[torch.Tensor] = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    out_dtype: torch.dtype = torch.bfloat16,
    enable_inv4: bool = True,
    k_out: Optional[torch.Tensor] = None,
    v_out: Optional[torch.Tensor] = None,
    force_ref: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """1-pass paged FP8 -> BF16/FP16 dequant with exact `+ RoPE(mu_pre, pos)` directly into optional output views."""
    n_tok = max(0, int(tok_end) - int(tok_start))
    block_size = int(k_cache.shape[1])
    n_kv = int(k_cache.shape[2])
    head_dim = int(k_cache.shape[3])
    dev = k_cache.device

    if k_out is None:
        k_out = torch.empty((n_tok, n_kv, head_dim), device=dev, dtype=out_dtype)
    if v_out is None:
        v_out = torch.empty((n_tok, n_kv, head_dim), device=dev, dtype=out_dtype)
    if n_tok == 0:
        return k_out, v_out

    use_inv4 = bool(enable_inv4 and mu_pre is not None and inv_freq is not None)
    ext = None
    if (
        not force_ref
        and k_cache.is_cuda
        and head_dim == 128
        and k_out.dtype in (torch.bfloat16, torch.float16)
        and k_out.dtype == v_out.dtype
        and k_cache.stride(3) == 1
        and v_cache.stride(3) == 1
        and k_out.stride(2) == 1
        and v_out.stride(2) == 1
    ):
        ext = load_inv4_v2_cuda_ext()

    if ext is not None:
        mu_t = mu_pre if mu_pre is not None else torch.empty((n_kv, head_dim), device=dev, dtype=torch.float32)
        if use_inv4 and inv_freq is not None:
            blk_cos, blk_sin, del_cos, del_sin = get_rope_block_tables_v2(
                inv_freq, 16, min_positions=max(131072, int(tok_end) + 16)
            )
        else:
            blk_cos = torch.empty((1, head_dim // 2), device=dev, dtype=torch.float32)
            blk_sin = del_cos = del_sin = blk_cos
        ext.inv4_v2_dequant_paged_kv_fp8(
            k_cache.view(torch.uint8),
            v_cache.view(torch.uint8),
            block_table_row.to(torch.int32),
            mu_t,
            blk_cos,
            blk_sin,
            del_cos,
            del_sin,
            k_out,
            v_out,
            int(tok_start),
            float(k_scale),
            float(v_scale),
            use_inv4,
        )
        return k_out, v_out

    # Exact CPU / general-head-dim PyTorch reference
    pos = torch.arange(int(tok_start), int(tok_end), device=dev, dtype=torch.int64)
    blk_idx = pos // block_size
    blk_off = pos % block_size
    phys_blks = block_table_row[blk_idx].to(torch.int64)

    k_r = (
        k_cache.view(torch.uint8)[phys_blks, blk_off].view(torch.float8_e4m3fn).to(torch.float32)
        * float(k_scale)
    )
    v_r = (
        v_cache.view(torch.uint8)[phys_blks, blk_off].view(torch.float8_e4m3fn).to(torch.float32)
        * float(v_scale)
    )
    if use_inv4 and mu_pre is not None and inv_freq is not None:
        mu_exp = mu_pre.to(device=dev, dtype=torch.float32).unsqueeze(0).expand(n_tok, -1, -1)
        mu_rot = apply_rope_neox_fp32(mu_exp, pos, inv_freq, inverse=False)
        k_r = k_r + mu_rot

    k_out.copy_(k_r.to(dtype=k_out.dtype))
    v_out.copy_(v_r.to(dtype=v_out.dtype))
    return k_out, v_out


def inv4_v2_fp8_paged_decode(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
    mu_pre: Optional[torch.Tensor] = None,
    inv_freq: Optional[torch.Tensor] = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    enable_inv4: bool = True,
    num_splits: Optional[int] = None,
    max_seq_len_hint: int = 16384,
    out: Optional[torch.Tensor] = None,
    force_ref: bool = False,
    allow_experimental_sm120: Optional[bool] = None,
) -> torch.Tensor:
    """Strict-parity `strict_parity_ozaki` INV-4 FP8 paged decode (+ guarded experimental SM_120)."""
    bsz, n_q, head_dim = query.shape
    block_size = int(k_cache.shape[1])
    n_kv = int(k_cache.shape[2])
    gqa = n_q // n_kv
    use_inv4 = bool(enable_inv4 and mu_pre is not None and inv_freq is not None)
    use_exp_sm120 = _resolve_experimental_sm120_flag(allow_experimental_sm120)

    if out is None:
        out = torch.empty_like(query)

    ext = None
    if (
        not force_ref
        and query.is_cuda
        and head_dim == 128
        and block_size in (16, 32, 64)
        and query.dtype in (torch.bfloat16, torch.float16)
        and query.stride(2) == 1
        and k_cache.stride(3) == 1
        and v_cache.stride(3) == 1
    ):
        ext = load_inv4_v2_cuda_ext()

    if ext is not None:
        if num_splits is None:
            hint = max(1, int(max_seq_len_hint))
            num_splits = pick_inv4_num_splits(bsz, n_kv, hint, block_size, device=query.device)
        mid_o, mid_lse = get_split_scratch_v2(query.device, bsz, n_kv, gqa, num_splits, head_dim)
        mu_t = mu_pre if mu_pre is not None else torch.empty((n_kv, head_dim), device=query.device, dtype=torch.float32)
        if use_inv4 and inv_freq is not None:
            blk_cos, blk_sin, del_cos, del_sin = get_rope_block_tables_v2(
                inv_freq, 16, min_positions=max(131072, int(max_seq_len_hint) + 16)
            )
        else:
            blk_cos = torch.empty((1, head_dim // 2), device=query.device, dtype=torch.float32)
            blk_sin = del_cos = del_sin = blk_cos

        args_17 = (
            query,
            k_cache.view(torch.uint8),
            v_cache.view(torch.uint8),
            block_tables.to(torch.int32),
            seq_lens.to(torch.int32),
            mu_t,
            blk_cos,
            blk_sin,
            del_cos,
            del_sin,
            mid_o,
            mid_lse,
            out,
            float(sm_scale),
            float(k_scale),
            float(v_scale),
            use_inv4,
        )
        if use_exp_sm120:
            try:
                ext.inv4_v2_fp8_paged_decode(*args_17, True)
            except TypeError:
                ext.inv4_v2_fp8_paged_decode(*args_17)
        else:
            ext.inv4_v2_fp8_paged_decode(*args_17)
        return out

    ref_out, _ = inv4_paged_decode_reference(
        query=query,
        k_cache_fp8=k_cache,
        v_cache_fp8=v_cache,
        block_tables=block_tables,
        seq_lens=seq_lens,
        sm_scale=sm_scale,
        mu_pre=mu_pre if use_inv4 else None,
        inv_freq=inv_freq if use_inv4 else None,
        k_scale=k_scale,
        v_scale=v_scale,
        return_logits=False,
    )
    out.copy_(ref_out.to(dtype=out.dtype))
    return out


def inv4_v2_fp8_paged_logits_verify(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
    mu_pre: Optional[torch.Tensor] = None,
    inv_freq: Optional[torch.Tensor] = None,
    k_scale: float = 1.0,
    enable_inv4: bool = True,
    max_seq_len: Optional[int] = None,
) -> torch.Tensor:
    """Diagnostic logits verification kernel for Dual-Row Ozaki INV-4 v2 CUDA."""
    ext = load_inv4_v2_cuda_ext()
    if ext is None or not query.is_cuda:
        raise RuntimeError("inv4_v2_fp8_paged_logits_verify requires CUDA and chelated_kv._inv4_v2_cuda")
    n_kv = int(k_cache.shape[2])
    head_dim = int(query.shape[2])
    use_inv4 = bool(enable_inv4 and mu_pre is not None and inv_freq is not None)
    max_sl = int(max_seq_len) if max_seq_len is not None else int(seq_lens.max().item())
    mu_t = mu_pre if mu_pre is not None else torch.empty((n_kv, head_dim), device=query.device, dtype=torch.float32)
    if use_inv4 and inv_freq is not None:
        blk_cos, blk_sin, del_cos, del_sin = get_rope_block_tables_v2(
            inv_freq, 16, min_positions=max(131072, max_sl + 16)
        )
    else:
        blk_cos = torch.empty((1, head_dim // 2), device=query.device, dtype=torch.float32)
        blk_sin = del_cos = del_sin = blk_cos
    return ext.inv4_v2_fp8_paged_logits_verify(
        query,
        k_cache.view(torch.uint8),
        block_tables.to(torch.int32),
        seq_lens.to(torch.int32),
        mu_t,
        blk_cos,
        blk_sin,
        del_cos,
        del_sin,
        float(sm_scale),
        float(k_scale),
        use_inv4,
        max_sl,
    )


_CALIBRATION_PROMOTED_META_KEYS: Tuple[str, ...] = (
    "calibration_hook_target",
    "fp8_sqnr_gain_db",
    "per_layer_sqnr_gain_max",
    "per_layer_sqnr_gains_db",
    "frac_layers_gt_5db",
)


def _find_k_norm_module(attn: Any) -> Optional[Any]:
    """Detect QK-Norm key normalization module (`attn.k_norm` or `k_norm` submodule) on Qwen3/Gemma/OLMo-2."""
    direct = getattr(attn, "k_norm", None)
    if direct is not None:
        return direct
    for alt_attr in ("k_layernorm", "key_norm", "k_rmsnorm"):
        cand = getattr(attn, alt_attr, None)
        if cand is not None:
            return cand
    named_mods = getattr(attn, "named_modules", None)
    if callable(named_mods):
        for name, mod in named_mods():
            if not name:
                continue
            leaf = name.rsplit(".", 1)[-1]
            if leaf in ("k_norm", "k_layernorm", "key_norm", "k_rmsnorm"):
                return mod
    return None


def _find_fused_qkv_proj(attn: Any) -> Optional[Any]:
    """Detect fused QKV projection module (`attn.qkv_proj` on Phi-4/Phi-4-mini/InternLM2, etc.)."""
    for attr in ("qkv_proj", "query_key_value", "W_pack"):
        cand = getattr(attn, attr, None)
        if cand is not None:
            return cand
    return None


def _reshape_hook_kv_tensor(t: torch.Tensor, seq_len: int, n_kv: int, head_dim: int) -> torch.Tensor:
    """Normalize hooked `k_proj` / `k_norm` / `v_proj` / sliced `qkv_proj` output into `[seq_len, n_kv, head_dim]`."""
    x = t.detach()
    if x.ndim == 4:
        if int(x.shape[1]) == seq_len and int(x.shape[2]) == n_kv and int(x.shape[3]) == head_dim:
            return x[0].contiguous()
        if int(x.shape[1]) == n_kv and int(x.shape[2]) == seq_len and int(x.shape[3]) == head_dim:
            return x[0].permute(1, 0, 2).contiguous()
    if x.ndim == 3 and int(x.shape[0]) == 1 and int(x.shape[1]) == seq_len:
        return x[0].reshape(seq_len, n_kv, head_dim).contiguous()
    return x.reshape(-1, n_kv, head_dim).contiguous()


def _slice_fused_qkv_tensor(
    t: torch.Tensor,
    seq_len: int,
    n_q: int,
    n_kv: int,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Slice fused `[..., q_size + 2 * kv_size]` QKV output into `(K, V)` of shape `[seq_len, n_kv, head_dim]`."""
    x = t.detach()
    q_size = int(n_q) * int(head_dim)
    kv_size = int(n_kv) * int(head_dim)
    expected_dim = q_size + 2 * kv_size
    actual_dim = int(x.shape[-1])
    if actual_dim != expected_dim:
        raise ValueError(
            f"Fused qkv_proj output last dim={actual_dim} does not match expected "
            f"q_size + 2*kv_size = {q_size} + 2*{kv_size} = {expected_dim} "
            f"(n_q={n_q}, n_kv={n_kv}, head_dim={head_dim})"
        )
    k_flat = x[..., q_size : q_size + kv_size]
    v_flat = x[..., q_size + kv_size : expected_dim]
    return (
        _reshape_hook_kv_tensor(k_flat, seq_len, n_kv, head_dim),
        _reshape_hook_kv_tensor(v_flat, seq_len, n_kv, head_dim),
    )


def save_inv4_calibration(
    path: Path,
    mu_pre_layers_fp16: torch.Tensor,
    inv_freq_fp32: torch.Tensor,
    model_id: str,
    rope_theta: float,
    k_scales: Optional[torch.Tensor] = None,
    v_scales: Optional[torch.Tensor] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Persist static INV-4 model constants (`28 KiB` FP16 on Qwen2.5-7B) + SQNR/hook metadata to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mu_fp16 = mu_pre_layers_fp16.detach().cpu().to(torch.float16).contiguous()
    inv_f = inv_freq_fp32.detach().cpu().to(torch.float32).contiguous()
    n_layers = int(mu_fp16.shape[0])
    ks = (
        k_scales.detach().cpu().to(torch.float32).contiguous()
        if k_scales is not None
        else torch.ones((n_layers,), dtype=torch.float32)
    )
    vs = (
        v_scales.detach().cpu().to(torch.float32).contiguous()
        if v_scales is not None
        else torch.ones((n_layers,), dtype=torch.float32)
    )
    meta_dict = dict(metadata or {})
    diag_src = meta_dict.get("diagnostics") if isinstance(meta_dict.get("diagnostics"), dict) else {}
    for key in _CALIBRATION_PROMOTED_META_KEYS:
        if key not in meta_dict and key in diag_src:
            meta_dict[key] = diag_src[key]
    payload: Dict[str, Any] = {
        "schema_version": "chelated_inv4_fp8_v1",
        "model_id": str(model_id),
        "rope_theta": float(rope_theta),
        "num_layers": n_layers,
        "num_kv_heads": int(mu_fp16.shape[1]),
        "head_dim": int(mu_fp16.shape[2]),
        "mu_pre_fp16": mu_fp16,
        "max_abs_mu_pre": round(float(mu_fp16.float().abs().max().item()), 4) if mu_fp16.numel() > 0 else 0.0,
        "inv_freq_fp32": inv_f,
        "k_scales_fp32": ks,
        "v_scales_fp32": vs,
        "mu_pre_bytes_fp16": int(mu_fp16.numel() * mu_fp16.element_size()),
        "metadata": meta_dict,
    }
    for key in _CALIBRATION_PROMOTED_META_KEYS:
        if key in meta_dict:
            payload[key] = meta_dict[key]
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    ret: Dict[str, Any] = {
        "path": str(path),
        "file_sha256": sha,
        "mu_pre_bytes_fp16": payload["mu_pre_bytes_fp16"],
        "mu_pre_kib_fp16": round(payload["mu_pre_bytes_fp16"] / 1024.0, 2),
        "num_layers": n_layers,
        "num_kv_heads": int(mu_fp16.shape[1]),
        "head_dim": int(mu_fp16.shape[2]),
    }
    for key in _CALIBRATION_PROMOTED_META_KEYS:
        if key in payload:
            ret[key] = payload[key]
    return ret


def load_inv4_calibration(path: Path | str, device: Optional[torch.device] = None) -> Dict[str, Any]:
    """Load persisted INV-4 static `mu_pre` constants onto `device`."""
    p = Path(path)
    data = torch.load(p, map_location="cpu", weights_only=False)
    if device is not None:
        data["mu_pre_fp32"] = data["mu_pre_fp16"].to(device=device, dtype=torch.float32).contiguous()
        data["inv_freq_fp32"] = data["inv_freq_fp32"].to(device=device, dtype=torch.float32).contiguous()
        data["k_scales_fp32"] = data["k_scales_fp32"].to(device=device, dtype=torch.float32).contiguous()
        data["v_scales_fp32"] = data["v_scales_fp32"].to(device=device, dtype=torch.float32).contiguous()
    else:
        data["mu_pre_fp32"] = data["mu_pre_fp16"].to(dtype=torch.float32).contiguous()
    return data


@torch.no_grad()
def calibrate_mu_pre_disjoint(
    model: Any,
    cal_ids_1d: torch.Tensor,
    n_sinks: int = 4,
    chunk_tok: int = 2048,
    use_unit_fp8_scale: bool = True,
    scale_headroom: float = 1.25,
) -> Dict[str, Any]:
    """Calibrate per-layer static `mu_pre` `[L, H_kv, D]` FP16 strictly on `cal_ids_1d` (`<= 4K` disjoint tokens).

    Auto-detects QK-Norm modules (`attn.k_norm` / `k_norm` submodule on Qwen3, Gemma, OLMo-2) and hooks
    **post-`k_norm`** (true pre-RoPE K) rather than pre-`k_norm` `k_proj`, AND transparently supports both
    separate `attn.k_proj`/`attn.v_proj` and fused `attn.qkv_proj` (`Phi-4` / `Phi-4-mini` / `InternLM2`,
    sliced by `(q_size, kv_size, kv_size)`). Computes calibrated post-RoPE `fp8_sqnr_gain_db`,
    `per_layer_sqnr_gains_db`, `per_layer_sqnr_gain_max`, and `frac_layers_gt_5db` required by the
    `1.0.0` paged-kernel 2D SQNR router gate.
    """
    t0 = time.perf_counter()
    device = next(model.parameters()).device
    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_q = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_q))
    head_dim = int(getattr(cfg, "head_dim", None) or (cfg.hidden_size // n_q))
    inv_freq, rope_theta = get_model_rope_inv_freq(model, head_dim=head_dim, device=device)

    total_len = int(cal_ids_1d.shape[0])
    sum_k_pre = [torch.zeros((n_kv, head_dim), device=device, dtype=torch.float64) for _ in range(n_layers)]
    count_k = [0 for _ in range(n_layers)]
    k_chunks_cpu: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    max_k_raw = 0.0
    max_k_bos_centered = 0.0
    max_k_body_centered = 0.0
    max_v_raw = 0.0
    layer_max_k_post_raw = [0.0 for _ in range(n_layers)]
    layer_max_rk = [0.0 for _ in range(n_layers)]
    layer_max_v = [0.0 for _ in range(n_layers)]

    captured_k: Dict[int, torch.Tensor] = {}
    captured_v: Dict[int, torch.Tensor] = {}
    hooks = []
    cur_chunk_len = [0]
    k_norm_hooked_layers = 0
    fused_qkv_hooked_layers = 0

    def _make_k_hook(idx: int):
        def _hk(_m, _inp, outp):
            t = outp[0] if isinstance(outp, tuple) else outp
            captured_k[idx] = _reshape_hook_kv_tensor(t, cur_chunk_len[0], n_kv, head_dim)

        return _hk

    def _make_v_hook(idx: int):
        def _hv(_m, _inp, outp):
            t = outp[0] if isinstance(outp, tuple) else outp
            captured_v[idx] = _reshape_hook_kv_tensor(t, cur_chunk_len[0], n_kv, head_dim)

        return _hv

    def _make_fused_qkv_hook(idx: int, *, capture_k: bool):
        def _hqkv(_m, _inp, outp):
            t = outp[0] if isinstance(outp, tuple) else outp
            k_sliced, v_sliced = _slice_fused_qkv_tensor(t, cur_chunk_len[0], n_q, n_kv, head_dim)
            if capture_k:
                captured_k[idx] = k_sliced
            captured_v[idx] = v_sliced

        return _hqkv

    for li, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        k_norm_mod = _find_k_norm_module(attn)
        k_proj_mod = getattr(attn, "k_proj", None)
        v_proj_mod = getattr(attn, "v_proj", None)
        if k_proj_mod is not None and v_proj_mod is not None:
            k_target = k_norm_mod if k_norm_mod is not None else k_proj_mod
            if k_norm_mod is not None:
                k_norm_hooked_layers += 1
            hooks.append(k_target.register_forward_hook(_make_k_hook(li)))
            hooks.append(v_proj_mod.register_forward_hook(_make_v_hook(li)))
        else:
            fused_qkv_mod = _find_fused_qkv_proj(attn)
            if fused_qkv_mod is None:
                raise AttributeError(
                    f"Layer {li} attention module ({type(attn).__name__}) exposes neither separate "
                    "k_proj/v_proj nor fused qkv_proj."
                )
            fused_qkv_hooked_layers += 1
            if k_norm_mod is not None:
                k_norm_hooked_layers += 1
                hooks.append(k_norm_mod.register_forward_hook(_make_k_hook(li)))
                hooks.append(fused_qkv_mod.register_forward_hook(_make_fused_qkv_hook(li, capture_k=False)))
            else:
                hooks.append(fused_qkv_mod.register_forward_hook(_make_fused_qkv_hook(li, capture_k=True)))

    if k_norm_hooked_layers > 0:
        calibration_hook_target = "k_norm"
    elif fused_qkv_hooked_layers > 0:
        calibration_hook_target = "qkv_proj"
    else:
        calibration_hook_target = "k_proj"

    try:
        pkv = None
        for s0 in range(0, total_len, chunk_tok):
            s1 = min(total_len, s0 + chunk_tok)
            cur_chunk_len[0] = s1 - s0
            inp = cal_ids_1d[s0:s1].unsqueeze(0).to(device)
            pos = torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0)
            captured_k.clear()
            captured_v.clear()
            out = model(input_ids=inp, position_ids=pos, past_key_values=pkv, use_cache=True, logits_to_keep=1)
            pkv = out.past_key_values
            for li in range(n_layers):
                kp = captured_k[li].to(torch.float32)
                vp = captured_v[li].to(torch.float32)
                max_k_raw = max(max_k_raw, float(kp.abs().max().item()))
                v_abs = float(vp.abs().max().item())
                max_v_raw = max(max_v_raw, v_abs)
                layer_max_v[li] = max(layer_max_v[li], v_abs)
                start_local = max(0, n_sinks - s0)
                if start_local < kp.shape[0]:
                    body = kp[start_local:]
                    sum_k_pre[li] += body.to(torch.float64).sum(dim=0)
                    count_k[li] += int(body.shape[0])
                k_chunks_cpu[li].append(kp.detach().cpu().to(torch.float16))
        del pkv
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        for h in hooks:
            h.remove()

    mu_layers = torch.stack(
        [(sum_k_pre[li] / max(1, count_k[li])).to(torch.float16) for li in range(n_layers)],
        dim=0,
    )

    # Single-layer post-RoPE evaluation (calibrated + unit-scale FP8 SQNR & per-layer gains)
    pos_all = torch.arange(0, total_len, device=device, dtype=torch.long)
    sig_sq_total = 0.0
    err_sq_unit_raw = 0.0
    err_sq_unit_inv4 = 0.0
    err_sq_cal_raw = 0.0
    err_sq_cal_inv4 = 0.0
    max_err_raw = 0.0
    max_err_inv4 = 0.0
    per_layer_sqnr_gains_db: List[float] = []
    cal_k_scales_raw_list: List[float] = []
    cal_k_scales_inv4_list: List[float] = []

    for li in range(n_layers):
        kp_all = torch.cat(k_chunks_cpu[li], dim=0)[:total_len].to(device=device, dtype=torch.float32)
        k_chunks_cpu[li].clear()
        mu_l = mu_layers[li].to(device=device, dtype=torch.float32).unsqueeze(0)
        k_post_raw = apply_rope_neox_fp32(kp_all, pos_all, inv_freq, inverse=False)
        k_post_cen = apply_rope_neox_fp32(kp_all - mu_l, pos_all, inv_freq, inverse=False)
        mu_rot = k_post_raw - k_post_cen

        m_raw = float(k_post_raw.abs().max().item()) if k_post_raw.numel() > 0 else 0.0
        m_cen = float(k_post_cen.abs().max().item()) if k_post_cen.numel() > 0 else 0.0
        layer_max_k_post_raw[li] = m_raw
        layer_max_rk[li] = m_cen

        if k_post_cen.shape[0] > 0:
            bos_end = min(n_sinks, int(k_post_cen.shape[0]))
            max_k_bos_centered = max(max_k_bos_centered, float(k_post_cen[:bos_end].abs().max().item()))
            if bos_end < k_post_cen.shape[0]:
                max_k_body_centered = max(
                    max_k_body_centered, float(k_post_cen[bos_end:].abs().max().item())
                )

        # Unit-scale FP8 diagnostics
        k_raw_u = k_post_raw.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)
        k_cen_u = k_post_cen.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)
        k_inv4_u = k_cen_u + mu_rot

        l_sig = float((k_post_raw * k_post_raw).sum().item())
        err_u_raw = (k_post_raw - k_raw_u).abs()
        err_u_inv4 = (k_post_raw - k_inv4_u).abs()
        sig_sq_total += l_sig
        err_sq_unit_raw += float((err_u_raw * err_u_raw).sum().item())
        err_sq_unit_inv4 += float((err_u_inv4 * err_u_inv4).sum().item())
        max_err_raw = max(max_err_raw, float(err_u_raw.max().item()))
        max_err_inv4 = max(max_err_inv4, float(err_u_inv4.max().item()))

        # Calibrated per-layer post-RoPE FP8 SQNR (paged-kernel empirical 2D router contract)
        ks_r = max(1e-4, m_raw * float(scale_headroom) / FP8_E4M3_MAX)
        ks_i = max(1e-4, m_cen * float(scale_headroom) / FP8_E4M3_MAX)
        cal_k_scales_raw_list.append(round(ks_r, 6))
        cal_k_scales_inv4_list.append(round(ks_i, 6))

        k_raw_c = (k_post_raw / ks_r).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32) * ks_r
        k_cen_c = (
            (k_post_cen / ks_i).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32) * ks_i
            + mu_rot
        )
        l_err_c_raw = float(((k_post_raw - k_raw_c) ** 2).sum().item())
        l_err_c_inv4 = float(((k_post_raw - k_cen_c) ** 2).sum().item())
        err_sq_cal_raw += l_err_c_raw
        err_sq_cal_inv4 += l_err_c_inv4

        l_sqnr_raw = 10.0 * math.log10(max(l_sig, 1e-12) / max(l_err_c_raw, 1e-12))
        l_sqnr_inv4 = 10.0 * math.log10(max(l_sig, 1e-12) / max(l_err_c_inv4, 1e-12))
        per_layer_sqnr_gains_db.append(round(l_sqnr_inv4 - l_sqnr_raw, 3))

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cal_v_scales_list = [round(max(1e-4, m * float(scale_headroom) / FP8_E4M3_MAX), 6) for m in layer_max_v]
    if use_unit_fp8_scale:
        k_scales = torch.ones((n_layers,), dtype=torch.float32)
        v_scales = torch.ones((n_layers,), dtype=torch.float32)
    else:
        k_scales = torch.tensor(
            [max(1e-4, m * float(scale_headroom) / FP8_E4M3_MAX) for m in layer_max_rk], dtype=torch.float32
        )
        v_scales = torch.tensor(
            [max(1e-4, m * float(scale_headroom) / FP8_E4M3_MAX) for m in layer_max_v], dtype=torch.float32
        )

    sqnr_unit_raw_db = 10.0 * math.log10(max(sig_sq_total, 1e-12) / max(err_sq_unit_raw, 1e-12))
    sqnr_unit_inv4_db = 10.0 * math.log10(max(sig_sq_total, 1e-12) / max(err_sq_unit_inv4, 1e-12))
    sqnr_cal_raw_db = 10.0 * math.log10(max(sig_sq_total, 1e-12) / max(err_sq_cal_raw, 1e-12))
    sqnr_cal_inv4_db = 10.0 * math.log10(max(sig_sq_total, 1e-12) / max(err_sq_cal_inv4, 1e-12))
    fp8_sqnr_gain_db = round(sqnr_cal_inv4_db - sqnr_cal_raw_db, 3)
    per_layer_sqnr_gain_max = round(max(per_layer_sqnr_gains_db), 3) if per_layer_sqnr_gains_db else 0.0
    frac_layers_gt_5db = round(
        sum(1 for g in per_layer_sqnr_gains_db if g >= 5.0) / max(1, len(per_layer_sqnr_gains_db)),
        4,
    )

    diagnostics: Dict[str, Any] = {
        "calibration_hook_target": calibration_hook_target,
        "k_norm_hooked_layers": k_norm_hooked_layers,
        "fused_qkv_hooked_layers": fused_qkv_hooked_layers,
        "calibration_tokens_total": total_len,
        "calibration_post_sink_tokens": int(count_k[0]) if count_k else 0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mu_pre_bytes_fp16": int(mu_layers.numel() * 2),
        "mu_pre_kib_fp16": round(mu_layers.numel() * 2 / 1024.0, 2),
        "max_abs_mu_pre": round(float(mu_layers.float().abs().max().item()), 4),
        "max_abs_k_raw": round(max_k_raw, 4),
        "max_abs_k_bos_centered": round(max_k_bos_centered, 4),
        "max_abs_k_body_centered": round(max_k_body_centered, 4),
        "max_abs_v_raw": round(max_v_raw, 4),
        "calibrated_fp8_raw_sqnr_db": round(sqnr_cal_raw_db, 3),
        "calibrated_fp8_inv4_sqnr_db": round(sqnr_cal_inv4_db, 3),
        "fp8_sqnr_gain_db": fp8_sqnr_gain_db,
        "per_layer_sqnr_gain_max": per_layer_sqnr_gain_max,
        "per_layer_sqnr_gains_db": per_layer_sqnr_gains_db,
        "frac_layers_gt_5db": frac_layers_gt_5db,
        "unit_scale_fp8_raw_sqnr_db": round(sqnr_unit_raw_db, 3),
        "unit_scale_fp8_inv4_sqnr_db": round(sqnr_unit_inv4_db, 3),
        "unit_scale_fp8_sqnr_gain_db": round(sqnr_unit_inv4_db - sqnr_unit_raw_db, 3),
        "unit_scale_fp8_raw_max_err": round(max_err_raw, 4),
        "unit_scale_fp8_inv4_max_err": round(max_err_inv4, 4),
        "layer_max_k_post_raw": [round(x, 4) for x in layer_max_k_post_raw],
        "layer_max_rk": [round(x, 4) for x in layer_max_rk],
        "layer_max_v": [round(x, 4) for x in layer_max_v],
        "calibrated_k_scales_raw": cal_k_scales_raw_list,
        "calibrated_k_scales_inv4": cal_k_scales_inv4_list,
        "calibrated_v_scales": cal_v_scales_list,
    }

    return {
        "mu_pre_fp16": mu_layers.detach().cpu(),
        "inv_freq_fp32": inv_freq.detach().cpu(),
        "rope_theta": rope_theta,
        "k_scales_fp32": k_scales,
        "v_scales_fp32": v_scales,
        "calibration_hook_target": calibration_hook_target,
        "fp8_sqnr_gain_db": fp8_sqnr_gain_db,
        "per_layer_sqnr_gain_max": per_layer_sqnr_gain_max,
        "per_layer_sqnr_gains_db": per_layer_sqnr_gains_db,
        "frac_layers_gt_5db": frac_layers_gt_5db,
        "diagnostics": diagnostics,
    }


__all__ = [
    "DC_SPLIT_MAG_THRESHOLD",
    "EXPERIMENTAL_SM120_ENV_VAR",
    "FP8_E4M3_MAX",
    "SM80_HIGH_BATCH_CTA_MULTIPLIER",
    "apply_rope_neox_fp32",
    "batched_kv_scatter_u8",
    "calibrate_mu_pre_disjoint",
    "compute_inv4_query_fold_bias_fp32",
    "evaluate_inv4_decode_regime",
    "get_model_rope_inv_freq",
    "get_rope_block_tables_v2",
    "get_split_scratch_v2",
    "inv4_paged_decode_reference",
    "inv4_v2_dequant_paged_kv_fp8",
    "inv4_v2_dispatch_info",
    "inv4_v2_fp8_paged_decode",
    "inv4_v2_fp8_paged_logits_verify",
    "inv4_v2_post_rope_center_fp8_cache",
    "load_inv4_calibration",
    "load_inv4_v2_cuda_ext",
    "make_rope_inv_freq",
    "pick_inv4_num_splits",
    "save_inv4_calibration",
]


def apply_inv4_reference_hook(
    q_rot: "torch.Tensor",
    k_pre: "torch.Tensor",
    mu_pre: "torch.Tensor",
    cos: "torch.Tensor",
    sin: "torch.Tensor",
    rotary_dim: int | None = None,
    interleaved: bool = False,
    fp8_scale: float | "torch.Tensor" | None = 1.0,
    expand_kv_heads: bool = True,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Exact reference pre-RoPE key-phase subtraction and inverse-RoPE query bias fold.

    Supports:
      - Arbitrary head_dim (e.g. 64, 128, 256)
      - Partial rotary factors (e.g. rot=64/128 on GLM-4-9B or rot=64/256 on Qwen4-35B-A3B)
      - Both NeoX half-split and interleaved even/odd RoPE layouts
      - Grouped-Query Attention (GQA) where q_rot has H_q heads and k_pre/mu_pre have H_kv heads
        with H_q % H_kv == 0 (when expand_kv_heads=True, k_residual is expanded to H_q so
        `einsum('...hqd,...hkd->...hqk', q_rot, k_res) + bias_logits` works directly).
      - Set fp8_scale=None to skip FP8 quantization and verify exact algebraic RoPE orthogonality.

    Returns (k_residual_dequant, bias_logits_q_dot_R_mu).
    """
    import torch

    d = k_pre.shape[-1]
    rdim = d if rotary_dim is None else int(rotary_dim)
    r_pre = k_pre - mu_pre

    def _apply_rope(x: "torch.Tensor") -> "torch.Tensor":
        x_rot = x[..., :rdim]
        x_pass = x[..., rdim:]
        if interleaved:
            x1, x2 = x_rot[..., 0::2], x_rot[..., 1::2]
            out_rot = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
        else:
            half = rdim // 2
            x1, x2 = x_rot[..., :half], x_rot[..., half:]
            out_rot = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        return torch.cat((out_rot, x_pass), dim=-1) if rdim < d else out_rot

    k_res_rot = _apply_rope(r_pre)
    if fp8_scale is None:
        k_res_deq = k_res_rot.to(q_rot.dtype)
    else:
        finfo = torch.finfo(torch.float8_e4m3fn)
        scaled = torch.clamp(k_res_rot / fp8_scale, finfo.min, finfo.max).to(torch.float8_e4m3fn)
        k_res_deq = scaled.to(q_rot.dtype) * fp8_scale

    r_mu = _apply_rope(mu_pre.expand_as(k_pre))
    if q_rot.ndim >= 3 and r_mu.ndim >= 3 and q_rot.shape[-3] != r_mu.shape[-3]:
        h_q, h_kv = int(q_rot.shape[-3]), int(r_mu.shape[-3])
        if h_kv <= 0 or h_q % h_kv != 0:
            raise ValueError(f"Query head count ({h_q}) must be an integer multiple of KV head count ({h_kv}).")
        gqa_group = h_q // h_kv
        r_mu_for_q = r_mu.repeat_interleave(gqa_group, dim=-3)
        if expand_kv_heads:
            k_res_deq = k_res_deq.repeat_interleave(gqa_group, dim=-3)
    else:
        r_mu_for_q = r_mu

    bias_logits = torch.einsum("...qd,...kd->...qk", q_rot.to(torch.float64), r_mu_for_q.to(torch.float64)).to(q_rot.dtype)
    return k_res_deq, bias_logits
