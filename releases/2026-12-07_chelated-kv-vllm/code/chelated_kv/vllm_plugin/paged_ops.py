"""Python bindings, flat-slab Page ABI (`ChelatedE8PageSpec`), unified codec math, and reference ops for vLLM V1 E8 PagedAttention.

Supports:
  - Unified Codec Modes (`E8CodecMode`):
      * `E8_RADIAL_2P25` : K,V = q4 + packed uint32 (fp16 scale | uint16 rmask) = 36 B/vec @ D=128 (2.25 stored bpd)
      * `E8_ASYM_2P69`   : K = q4+q2 (50 B/vec), V = radial q4 (36 B/vec)       = 43 B/vec @ D=128 (2.6875 stored bpd)
      * `E8_Q4Q2_3P125`  : K,V = q4+q2 (50 B/vec, radial bits disabled)         = 50 B/vec @ D=128 (3.125 stored bpd)
      * `E8_Q4_2P125`    : K,V = q4 + fp16 scale (34 B/vec @ D=128, 2.125 stored bpd)
  - Exact Thread 2 codec math:
      * 0-bit per-token MMSE scale refinement s* = (x . y_tilde) / ||y_tilde||^2 with opt_s=1.12
      * 2-stage Voronoi E8/q4+q2 residual quantization (opt_s=1.06, res_scale=0.45) + joint MMSE s*
      * 64-token page-local James-Stein shrunk `mu_k_rot` (snr_sq_gate=0.12) frozen per physical page
  - Single vLLM V1 scheduler-owned flat `uint8` KV slab `[num_blocks, bytes_per_block]`
  - HEAD_DIM in {64, 128, 256}, block_size in {16, 32, 64}, G_ACT in {1, 2, 4, 5, 6, 7, 8, 16}
  - Full 16K -> 1M (1,048,576) token cache-size ladder with strict int64_t indexing.
"""

from __future__ import annotations

import importlib.util
import math
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.cpp_extension import _get_build_directory, load as load_cpp_ext


SUPPORTED_HEAD_DIMS: Tuple[int, ...] = (64, 128, 256)
SUPPORTED_BLOCK_SIZES: Tuple[int, ...] = (16, 32, 64)
SUPPORTED_G_ACTS: Tuple[int, ...] = (1, 2, 4, 5, 6, 7, 8, 16)
CACHE_SIZE_LADDER: Tuple[int, ...] = (
    16_384,
    32_768,
    65_536,
    131_072,
    262_144,
    524_288,
    1_048_576,
)

# Canonical E8 v5 codec constants for the 2.69-bit E8 lattice codebook
DEFAULT_OPT_S_RAD: float = 1.12
DEFAULT_OPT_S_Q4Q2: float = 1.06
DEFAULT_RES_SCALE_Q4Q2: float = 0.45
DEFAULT_R_THR: float = 2.86
DEFAULT_R_LO: float = 2.35 / math.sqrt(8.0)
DEFAULT_R_HI: float = 3.36 / math.sqrt(8.0)
DEFAULT_JS_SNR_SQ_GATE: float = 0.12

# Canonical D4 (2 KB SMEM LUT + 128 B Q2) codec constants for the 2.69-bit D4 lattice codebook
DEFAULT_OPT_S_D4_RAD: float = 0.825
DEFAULT_OPT_S_D4_Q4Q2: float = 0.830
DEFAULT_R_LO_D4: float = 0.8087
DEFAULT_R_HI_D4: float = 1.1946

_PAGED_EXT = None
_PAGED_EXT_TRIED = False
_D4_Q16_EXT = None
_D4_Q16_EXT_TRIED = False
_D4_Q16_SCRATCH_CACHE: Dict[Tuple[int, int, int, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
_LUT_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_D4_LUT_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_H_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


def _align_up_bytes(n: int, align: int = 16) -> int:
    return ((n + align - 1) // align) * align


class E8CodecMode(str, Enum):
    """Canonical USAXSI Voronoi-E8 & 2KB-SMEM Voronoi-D4 KV-cache codec profiles.

    - `E8_ASYM_2P69` (PRIMARY DEFAULT): K=q4+q2 (`50 B/vec`), V=radial-q4 (`36 B/vec`), `2.6875` stored bpd (`2.98x` vs FP8).
    - `D4_ASYM_2P69` (2KB-SMEM datacenter fast tier): K=D4 q4+q2, V=D4 radial-q4, `2.6875` stored bpd.
    - `E8_RADIAL_2P25` / `D4_RADIAL_2P25` (opt-in `max-density-prose`): K,V=radial-q4 (`36 B/vec`), `2.25` stored bpd (`3.56x` vs FP8).
    - `E8_Q4Q2_3P125` (LEGACY / SUPERSEDED BY `E8_ASYM_2P69`): K,V=q4+q2 non-radial (`50 B/vec`, `3.125` stored bpd);
      retained strictly for backward-compatible receipts and unit tests.
    - `E8_Q4_2P125`: legacy base q4 without radial bit (`34 B/vec`).
    """

    E8_RADIAL_2P25 = "E8_RADIAL_2P25"
    E8_ASYM_2P69 = "E8_ASYM_2P69"
    E8_Q4Q2_3P125 = "E8_Q4Q2_3P125"
    E8_Q4Q2_RAD1B_3P19 = "E8_Q4Q2_RAD1B_3P19"
    E8_Q4_2P125 = "E8_Q4_2P125"
    D4_RADIAL_2P25 = "D4_RADIAL_2P25"
    D4_ASYM_2P69 = "D4_ASYM_2P69"
    D4_Q4Q2_3P125 = "D4_Q4Q2_3P125"
    D4_Q4Q2_RAD1B_3P19 = "D4_Q4Q2_RAD1B_3P19"

    @classmethod
    def coerce(cls, mode: "E8CodecMode | str | None", use_rad1b: Optional[bool] = None) -> "E8CodecMode":
        if mode is None:
            if use_rad1b is None:
                return cls.E8_ASYM_2P69  # Primary production default (2.6875 stored bpd, 2.98x vs FP8)
            return cls.E8_RADIAL_2P25 if use_rad1b else cls.E8_Q4_2P125
        if isinstance(mode, cls):
            return mode
        key = str(mode).strip().upper()
        aliases = {
            "DEFAULT": cls.E8_ASYM_2P69,
            "CODING": cls.E8_ASYM_2P69,
            "ASYM": cls.E8_ASYM_2P69,
            "E8-ASYM": cls.E8_ASYM_2P69,
            "E8-ASYM-2.69": cls.E8_ASYM_2P69,
            "HIGH-PRECISION": cls.E8_Q4Q2_3P125,
            "HIGH_PRECISION": cls.E8_Q4Q2_3P125,
            "Q4Q2": cls.E8_Q4Q2_3P125,
            "E8_Q4Q2_RAD1B": cls.E8_Q4Q2_RAD1B_3P19,
            "E8-Q4Q2-RAD1B": cls.E8_Q4Q2_RAD1B_3P19,
            "E8_3P19": cls.E8_Q4Q2_RAD1B_3P19,
            "E8-3P19": cls.E8_Q4Q2_RAD1B_3P19,
            "E8_RADIAL_V": cls.E8_Q4Q2_RAD1B_3P19,
            "MAX-DENSITY-PROSE": cls.E8_RADIAL_2P25,
            "MAX_DENSITY_PROSE": cls.E8_RADIAL_2P25,
            "PROSE": cls.E8_RADIAL_2P25,
            "D4": cls.D4_ASYM_2P69,
            "D4_ASYM": cls.D4_ASYM_2P69,
            "D4-ASYM": cls.D4_ASYM_2P69,
            "D4-ASYM-2.69": cls.D4_ASYM_2P69,
            "D4_RADIAL": cls.D4_RADIAL_2P25,
            "D4-RADIAL": cls.D4_RADIAL_2P25,
            "D4_Q4Q2": cls.D4_Q4Q2_3P125,
            "D4-Q4Q2": cls.D4_Q4Q2_3P125,
            "D4_3P125": cls.D4_Q4Q2_3P125,
            "D4_Q4Q2_RAD1B": cls.D4_Q4Q2_RAD1B_3P19,
            "D4-Q4Q2-RAD1B": cls.D4_Q4Q2_RAD1B_3P19,
            "D4_3P19": cls.D4_Q4Q2_RAD1B_3P19,
            "D4-3P19": cls.D4_Q4Q2_RAD1B_3P19,
            "D4_RADIAL_V": cls.D4_Q4Q2_RAD1B_3P19,
            "CODING_HD": cls.D4_Q4Q2_RAD1B_3P19,
        }
        if key in aliases:
            return aliases[key]
        for member in cls:
            if member.value == key:
                return member
        raise ValueError(
            f"Unknown E8CodecMode={mode!r}; supported={[m.value for m in cls]} + aliases={sorted(aliases)}"
        )

    @property
    def is_d4(self) -> bool:
        return self in (
            E8CodecMode.D4_RADIAL_2P25,
            E8CodecMode.D4_ASYM_2P69,
            E8CodecMode.D4_Q4Q2_3P125,
            E8CodecMode.D4_Q4Q2_RAD1B_3P19,
        )

    @property
    def k_has_rad1b(self) -> bool:
        return self in (E8CodecMode.E8_RADIAL_2P25, E8CodecMode.D4_RADIAL_2P25)

    @property
    def v_has_rad1b(self) -> bool:
        return self in (
            E8CodecMode.E8_RADIAL_2P25,
            E8CodecMode.E8_ASYM_2P69,
            E8CodecMode.E8_Q4Q2_RAD1B_3P19,
            E8CodecMode.D4_RADIAL_2P25,
            E8CodecMode.D4_ASYM_2P69,
            E8CodecMode.D4_Q4Q2_RAD1B_3P19,
        )

    @property
    def k_has_res2(self) -> bool:
        return self in (
            E8CodecMode.E8_ASYM_2P69,
            E8CodecMode.E8_Q4Q2_3P125,
            E8CodecMode.E8_Q4Q2_RAD1B_3P19,
            E8CodecMode.D4_ASYM_2P69,
            E8CodecMode.D4_Q4Q2_3P125,
            E8CodecMode.D4_Q4Q2_RAD1B_3P19,
        )

    @property
    def v_has_res2(self) -> bool:
        return self in (
            E8CodecMode.E8_Q4Q2_3P125,
            E8CodecMode.E8_Q4Q2_RAD1B_3P19,
            E8CodecMode.D4_Q4Q2_3P125,
            E8CodecMode.D4_Q4Q2_RAD1B_3P19,
        )


@dataclass(frozen=True)
class ChelatedE8PageSpec:
    """Exact byte-level ABI for a single vLLM V1 scheduler-owned flat `uint8` physical KV page.

    One physical block holds `block_size` tokens x `num_kv_heads` heads x `head_dim` dims:
      - `k_code`, `v_code`          : `[block_size, H_kv, D/8]` int16
      - `k_scale`, `v_scale`        : either packed `uint32` `(fp16 scale | uint16 rmask)` for D<=128
                                      when radial is enabled (exact 36 B/vec at D=128!), or fp16 scale
      - `k_rmask`, `v_rmask`        : unpacked `int32` rmask ONLY when D==256 and radial enabled
      - `k_res2`, `v_res2`          : `[block_size, H_kv, D/8]` uint8 (only if enabled independently)
      - `page_mu_k_rot`             : `[H_kv, D]` float16 deterministic page-local James-Stein mean
      - `page_k_absmax`             : `[H_kv]` float32 exact per-page k_absmax for tight Haar bounds
    All regions are 16-byte aligned and total `bytes_per_block` is 16-byte aligned.
    """

    block_size: int
    num_kv_heads: int
    head_dim: int
    codec_mode: E8CodecMode
    k_has_rad1b: bool
    v_has_rad1b: bool
    k_has_res2: bool
    v_has_res2: bool
    k_packed_scale_rmask: bool
    v_packed_scale_rmask: bool
    k_rmask_elem_bytes: int
    v_rmask_elem_bytes: int
    k_code_off: int
    v_code_off: int
    k_scale_off: int
    v_scale_off: int
    k_rmask_off: int
    v_rmask_off: int
    k_res2_off: int
    v_res2_off: int
    page_mu_k_off: int
    page_k_absmax_off: int
    bytes_per_block: int
    k_bytes_per_vec: int
    v_bytes_per_vec: int
    payload_bpd: float
    stored_bpd: float
    is_d4: bool = False

    @classmethod
    def build(
        cls,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        codec_mode: "E8CodecMode | str" = E8CodecMode.E8_RADIAL_2P25,
        include_page_mu_k: bool = True,
    ) -> "ChelatedE8PageSpec":
        if head_dim not in SUPPORTED_HEAD_DIMS:
            raise ValueError(f"Unsupported head_dim={head_dim}; supported={SUPPORTED_HEAD_DIMS}")
        if block_size not in SUPPORTED_BLOCK_SIZES:
            raise ValueError(f"Unsupported block_size={block_size}; supported={SUPPORTED_BLOCK_SIZES}")
        if num_kv_heads < 1:
            raise ValueError(f"num_kv_heads must be >= 1, got {num_kv_heads}")

        mode = E8CodecMode.coerce(codec_mode)
        if mode.is_d4 and head_dim != 128:
            raise ValueError(f"D4 codec mode {mode.value} requires head_dim=128, got {head_dim}")
        k_rad = mode.k_has_rad1b
        v_rad = mode.v_has_rad1b
        k_res = mode.k_has_res2
        v_res = mode.v_has_res2

        # Pack (fp16 scale, uint16 rmask) into one uint32 (4 B/vec) for D <= 128!
        k_packed = bool(k_rad and head_dim <= 128)
        v_packed = bool(v_rad and head_dim <= 128)
        k_rm_eb = 0 if (not k_rad or k_packed) else 4
        v_rm_eb = 0 if (not v_rad or v_packed) else 4

        blocks_per_tok = head_dim // 8
        slots = block_size * num_kv_heads

        cursor = 0
        k_code_off = cursor
        cursor = _align_up_bytes(cursor + slots * blocks_per_tok * 2, 16)

        v_code_off = cursor
        cursor = _align_up_bytes(cursor + slots * blocks_per_tok * 2, 16)

        k_scale_off = cursor
        cursor = _align_up_bytes(cursor + slots * (4 if k_packed else 2), 16)

        v_scale_off = cursor
        cursor = _align_up_bytes(cursor + slots * (4 if v_packed else 2), 16)

        if k_rm_eb > 0:
            k_rmask_off = cursor
            cursor = _align_up_bytes(cursor + slots * k_rm_eb, 16)
        else:
            k_rmask_off = -1

        if v_rm_eb > 0:
            v_rmask_off = cursor
            cursor = _align_up_bytes(cursor + slots * v_rm_eb, 16)
        else:
            v_rmask_off = -1

        if k_res:
            k_res2_off = cursor
            cursor = _align_up_bytes(cursor + slots * blocks_per_tok, 16)
        else:
            k_res2_off = -1

        if v_res:
            v_res2_off = cursor
            cursor = _align_up_bytes(cursor + slots * blocks_per_tok, 16)
        else:
            v_res2_off = -1

        # Page-local deterministic James-Stein mu_k_rot: [H_kv, head_dim] fp16 (0 B when static_pre_rope mode!)
        if include_page_mu_k:
            page_mu_k_off = cursor
            cursor = _align_up_bytes(cursor + num_kv_heads * head_dim * 2, 16)
        else:
            page_mu_k_off = -1

        # Page-local exact k_absmax: [H_kv] float32
        page_k_absmax_off = cursor
        cursor = _align_up_bytes(cursor + num_kv_heads * 4, 16)

        bytes_per_block = cursor

        # Exact per-vector byte accounting (excluding amortized page-local mu_k_rot & padding)
        k_vec_bytes = blocks_per_tok * 2 + (4 if k_packed else (2 + k_rm_eb)) + (blocks_per_tok if k_res else 0)
        v_vec_bytes = blocks_per_tok * 2 + (4 if v_packed else (2 + v_rm_eb)) + (blocks_per_tok if v_res else 0)

        # Standardized bitrate accounting: payload bpd (codes + rbits + res2) vs stored bpd (incl. scale)
        k_payload_bits = blocks_per_tok * 16 + (blocks_per_tok if k_rad else 0) + (blocks_per_tok * 8 if k_res else 0)
        v_payload_bits = blocks_per_tok * 16 + (blocks_per_tok if v_rad else 0) + (blocks_per_tok * 8 if v_res else 0)
        payload_bpd = 0.5 * (k_payload_bits + v_payload_bits) / float(head_dim)
        stored_bpd = 0.5 * (k_vec_bytes + v_vec_bytes) * 8.0 / float(head_dim)

        return cls(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            codec_mode=mode,
            k_has_rad1b=k_rad,
            v_has_rad1b=v_rad,
            k_has_res2=k_res,
            v_has_res2=v_res,
            k_packed_scale_rmask=k_packed,
            v_packed_scale_rmask=v_packed,
            k_rmask_elem_bytes=k_rm_eb,
            v_rmask_elem_bytes=v_rm_eb,
            k_code_off=k_code_off,
            v_code_off=v_code_off,
            k_scale_off=k_scale_off,
            v_scale_off=v_scale_off,
            k_rmask_off=k_rmask_off,
            v_rmask_off=v_rmask_off,
            k_res2_off=k_res2_off,
            v_res2_off=v_res2_off,
            page_mu_k_off=page_mu_k_off,
            page_k_absmax_off=page_k_absmax_off,
            bytes_per_block=bytes_per_block,
            k_bytes_per_vec=k_vec_bytes,
            v_bytes_per_vec=v_vec_bytes,
            payload_bpd=payload_bpd,
            stored_bpd=stored_bpd,
            is_d4=mode.is_d4,
        )

    def kv_cache_shape(self, num_blocks: int) -> Tuple[int, int]:
        """Exact flat `uint8` tensor shape matching vLLM V1's KV allocator."""
        return (int(num_blocks), int(self.bytes_per_block))

    @property
    def kv_cache_dtype(self) -> torch.dtype:
        return torch.uint8

    def resident_vram_bpd(self, seq_len: int = 32_768, window_tokens: int = 128, n_sinks: int = 4) -> float:
        """Resident VRAM bpd including full slab alignment, page-local mu_k_rot, sinks & BF16 window."""
        n_blocks = max(1, (int(seq_len) + self.block_size - 1) // self.block_size)
        slab_bytes = n_blocks * self.bytes_per_block
        exact_toks = min(int(seq_len), int(n_sinks) + int(window_tokens))
        exact_bytes = 2 * exact_toks * self.num_kv_heads * self.head_dim * 2
        total_bits = (slab_bytes + exact_bytes) * 8.0
        denom_dims = 2.0 * max(1, int(seq_len)) * self.num_kv_heads * self.head_dim
        return total_bits / denom_dims

    def bitrate_summary(self, seq_len: int = 32_768) -> Dict[str, float]:
        res_bpd = self.resident_vram_bpd(seq_len=seq_len)
        return {
            "payload_bpd": round(self.payload_bpd, 4),
            "stored_bpd": round(self.stored_bpd, 4),
            "resident_vram_bpd": round(res_bpd, 4),
            "compression_vs_fp8_stored_x": round(8.0 / self.stored_bpd, 3),
            "compression_vs_bf16_stored_x": round(16.0 / self.stored_bpd, 3),
            "bytes_per_block": float(self.bytes_per_block),
        }

    def allocate_slab(self, num_blocks: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(self.kv_cache_shape(num_blocks), device=device, dtype=torch.uint8)

    def slice_slab(self, slab: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        """Return zero-copy strided tensor views directly over the scheduler-owned flat `uint8` slab."""
        if slab.dtype != torch.uint8 or slab.ndim != 2 or int(slab.shape[1]) < self.bytes_per_block:
            raise ValueError(
                f"Expected flat uint8 slab [num_blocks, >= {self.bytes_per_block}], "
                f"got shape={tuple(slab.shape)}, dtype={slab.dtype}"
            )
        n_blks = int(slab.shape[0])
        bs = self.block_size
        h_kv = self.num_kv_heads
        d = self.head_dim
        m = d // 8

        def _view(byte_off: int, shape: Tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            eb = torch.empty((), dtype=dtype).element_size()
            inner = math.prod(shape[1:])
            raw = slab[:, byte_off : byte_off + inner * eb].view(dtype)
            strides = [raw.stride(0)]
            rem = inner
            for dim_sz in shape[1:]:
                rem //= dim_sz
                strides.append(rem)
            return torch.as_strided(raw, size=shape, stride=tuple(strides))

        k_code = _view(self.k_code_off, (n_blks, bs, h_kv, m), torch.int16)
        v_code = _view(self.v_code_off, (n_blks, bs, h_kv, m), torch.int16)

        if self.k_packed_scale_rmask:
            k_sr_i16 = _view(self.k_scale_off, (n_blks, bs, h_kv, 2), torch.int16)
            k_scale = k_sr_i16.view(torch.float16)[..., 0]
            k_rmask: Optional[torch.Tensor] = k_sr_i16[..., 1]
            k_scale_rmask: Optional[torch.Tensor] = _view(self.k_scale_off, (n_blks, bs, h_kv), torch.int32)
        else:
            k_scale = _view(self.k_scale_off, (n_blks, bs, h_kv), torch.float16)
            k_rmask = (
                _view(self.k_rmask_off, (n_blks, bs, h_kv), torch.int32)
                if self.k_rmask_off >= 0
                else None
            )
            k_scale_rmask = None

        if self.v_packed_scale_rmask:
            v_sr_i16 = _view(self.v_scale_off, (n_blks, bs, h_kv, 2), torch.int16)
            v_scale = v_sr_i16.view(torch.float16)[..., 0]
            v_rmask: Optional[torch.Tensor] = v_sr_i16[..., 1]
            v_scale_rmask: Optional[torch.Tensor] = _view(self.v_scale_off, (n_blks, bs, h_kv), torch.int32)
        else:
            v_scale = _view(self.v_scale_off, (n_blks, bs, h_kv), torch.float16)
            v_rmask = (
                _view(self.v_rmask_off, (n_blks, bs, h_kv), torch.int32)
                if self.v_rmask_off >= 0
                else None
            )
            v_scale_rmask = None

        k_res2 = _view(self.k_res2_off, (n_blks, bs, h_kv, m), torch.uint8) if self.k_res2_off >= 0 else None
        v_res2 = _view(self.v_res2_off, (n_blks, bs, h_kv, m), torch.uint8) if self.v_res2_off >= 0 else None
        page_mu_k_rot = (
            _view(self.page_mu_k_off, (n_blks, h_kv, d), torch.float16)
            if self.page_mu_k_off >= 0
            else None
        )
        page_k_absmax = _view(self.page_k_absmax_off, (n_blks, h_kv), torch.float32)

        return {
            "k_code": k_code,
            "v_code": v_code,
            "k_scale": k_scale,
            "v_scale": v_scale,
            "k_rmask": k_rmask,
            "v_rmask": v_rmask,
            "k_scale_rmask": k_scale_rmask,
            "v_scale_rmask": v_scale_rmask,
            "k_res2": k_res2,
            "v_res2": v_res2,
            "page_mu_k_rot": page_mu_k_rot,
            "page_k_absmax": page_k_absmax,
        }


def get_hadamard(head_dim: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Normalized Walsh-Hadamard matrix H_D for D in {64, 128, 256}."""
    if head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"Unsupported head_dim={head_dim}; expected one of {SUPPORTED_HEAD_DIMS}")
    key = (head_dim, str(device), dtype)
    if key not in _H_CACHE:
        H = torch.tensor([[1.0]], dtype=torch.float32, device=device)
        while H.shape[0] < head_dim:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        H = H / math.sqrt(float(head_dim))
        _H_CACHE[key] = H.to(dtype=dtype).contiguous()
    return _H_CACHE[key]


def make_ortho_signs(
    head_dim: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build deterministic +/-1 sign vector `signs` such that `R = diag(signs) @ H_D`."""
    rng = np.random.default_rng(seed)
    return torch.from_numpy(rng.choice([-1.0, 1.0], size=head_dim).astype(np.float32)).to(
        device=device, dtype=dtype
    ).contiguous()


def make_ortho_signs_and_matrix(
    head_dim: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(sign_vec [D], R = diag(sign_vec) @ H_D)` so `x @ R == FWHT(x * sign_vec)` and `y @ R.T == FWHT(y) * sign_vec`."""
    signs = make_ortho_signs(head_dim=head_dim, seed=seed, device=device, dtype=dtype)
    H = get_hadamard(head_dim, device=device, dtype=dtype)
    R = (signs[:, None] * H).contiguous()
    return signs, R


def make_ortho_matrix(
    head_dim: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build orthogonal R = diag(signs) @ H_D so x_rot = x @ R and inv_rot = y @ R.T."""
    _, R = make_ortho_signs_and_matrix(head_dim=head_dim, seed=seed, device=device, dtype=dtype)
    return R


def _nearest_e8_torch(u: torch.Tensor) -> torch.Tensor:
    z0 = torch.round(u)
    odd0 = (z0.sum(dim=-1).to(torch.int64) & 1) != 0
    step0 = torch.where(u >= z0, 1.0, -1.0)
    d0 = (z0 + step0 - u).square() - (z0 - u).square()
    idx0 = d0.argmin(dim=-1, keepdim=True)
    z0 = z0.clone()
    z0.scatter_add_(
        -1,
        idx0,
        torch.where(odd0.unsqueeze(-1), step0.gather(-1, idx0), torch.zeros_like(idx0, dtype=u.dtype)),
    )
    sse0 = (z0 - u).square().sum(dim=-1)

    uh = u - 0.5
    z1 = torch.round(uh)
    odd1 = (z1.sum(dim=-1).to(torch.int64) & 1) != 0
    step1 = torch.where(uh >= z1, 1.0, -1.0)
    d1 = (z1 + step1 - uh).square() - (z1 - uh).square()
    idx1 = d1.argmin(dim=-1, keepdim=True)
    z1 = z1.clone()
    z1.scatter_add_(
        -1,
        idx1,
        torch.where(odd1.unsqueeze(-1), step1.gather(-1, idx1), torch.zeros_like(idx1, dtype=u.dtype)),
    )
    p1 = z1 + 0.5
    sse1 = (p1 - u).square().sum(dim=-1)
    return torch.where((sse1 < sse0).unsqueeze(-1), p1, z0)


def get_e8_tables_v5(
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(G, G_inv, a_vec, LUT_Q4_H2 [65536, 8] fp16, LUT_Q2_H2 [256, 8] fp16)` on `device`."""
    key = str(device)
    if key in _LUT_CACHE:
        return _LUT_CACHE[key]

    G_np = np.array(
        [
            [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0],
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    G_inv_np = np.linalg.inv(G_np)
    a_np = np.array([0.0137, -0.0211, 0.0089, -0.0173, 0.0241, -0.0067, 0.0193, -0.0119], dtype=np.float32)

    G = torch.from_numpy(G_np.astype(np.float32)).to(device)
    G_inv = torch.from_numpy(G_inv_np.astype(np.float32)).to(device)
    a_vec = torch.from_numpy(a_np).to(device)

    idx4 = torch.arange(65536, device=device, dtype=torch.int64)
    shifts4 = torch.arange(0, 16, 2, device=device, dtype=torch.int64)
    b4 = ((idx4[:, None] >> shifts4[None, :]) & 3).float()
    y4 = b4 @ G
    c4 = y4 - 4.0 * _nearest_e8_torch((y4 - a_vec[None, :]) * 0.25)
    lut_q4_h2 = c4.to(torch.float16).contiguous()

    idx2 = torch.arange(256, device=device, dtype=torch.int64)
    shifts2 = torch.arange(0, 8, 1, device=device, dtype=torch.int64)
    b2 = ((idx2[:, None] >> shifts2[None, :]) & 1).float()
    y2 = b2 @ G
    c2 = y2 - 2.0 * _nearest_e8_torch((y2 - a_vec[None, :]) * 0.5)
    lut_q2_h2 = c2.to(torch.float16).contiguous()

    _LUT_CACHE[key] = (G, G_inv, a_vec, lut_q4_h2, lut_q2_h2)
    return _LUT_CACHE[key]


def get_e8_tables(
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(G, G_inv, a_vec, LUT_Q4_H2 [65536, 8] fp16)` (4-tuple backward-compat API)."""
    G, G_inv, a_vec, lut_q4_h2, _ = get_e8_tables_v5(device)
    return G, G_inv, a_vec, lut_q4_h2


def get_e8_q2_table(device: torch.device) -> torch.Tensor:
    """Return exact 4 KB `LUT_Q2_H2 [256, 8] fp16` table on `device`."""
    return get_e8_tables_v5(device)[4]


def _nearest_d4_torch(u: torch.Tensor) -> torch.Tensor:
    z = torch.round(u)
    odd = (z.sum(dim=-1).to(torch.int64) & 1) != 0
    step = torch.where(u >= z, 1.0, -1.0)
    d = (z + step - u).square() - (z - u).square()
    idx = d.argmin(dim=-1, keepdim=True)
    z = z.clone()
    z.scatter_add_(
        -1,
        idx,
        torch.where(odd.unsqueeze(-1), step.gather(-1, idx), torch.zeros_like(idx, dtype=u.dtype)),
    )
    return z


def get_d4_tables_v5(
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(G4, G4_inv, a4_vec, LUT_D4_H2 [256, 4] fp16 = 2.0 KB, LUT_D4_Q2 [16, 4] fp16 = 128 B)` on `device`."""
    key = str(device)
    if key in _D4_LUT_CACHE:
        return _D4_LUT_CACHE[key]

    G4_np = np.array(
        [
            [2.0, 0.0, 0.0, 0.0],
            [-1.0, 1.0, 0.0, 0.0],
            [0.0, -1.0, 1.0, 0.0],
            [0.0, 0.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    )
    G4_inv_np = np.linalg.inv(G4_np)
    a4_np = np.array([0.0137, -0.0211, 0.0089, -0.0173], dtype=np.float32)

    G4 = torch.from_numpy(G4_np.astype(np.float32)).to(device)
    G4_inv = torch.from_numpy(G4_inv_np.astype(np.float32)).to(device)
    a4_vec = torch.from_numpy(a4_np).to(device)

    idx4 = torch.arange(256, device=device, dtype=torch.int64)
    shifts4 = torch.tensor([0, 2, 4, 6], device=device, dtype=torch.int64)
    b4 = ((idx4[:, None] >> shifts4[None, :]) & 3).float()
    y4 = b4 @ G4
    c4 = y4 - 4.0 * _nearest_d4_torch((y4 - a4_vec[None, :]) * 0.25)
    lut_d4_h2 = c4.to(torch.float16).contiguous()

    idx2 = torch.arange(16, device=device, dtype=torch.int64)
    shifts2 = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.int64)
    b2 = ((idx2[:, None] >> shifts2[None, :]) & 1).float()
    y2 = b2 @ G4
    c2 = y2 - 2.0 * _nearest_d4_torch((y2 - a4_vec[None, :]) * 0.5)
    lut_d4_q2 = c2.to(torch.float16).contiguous()

    _D4_LUT_CACHE[key] = (G4, G4_inv, a4_vec, lut_d4_h2, lut_d4_q2)
    return _D4_LUT_CACHE[key]


def make_rope_inv_freq(
    head_dim: int,
    rope_theta: float = 1_000_000.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Build standard NeoX RoPE inverse frequencies `[head_dim // 2]` in float32."""
    dev = device or torch.device("cpu")
    idx = torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32)
    return (1.0 / (float(rope_theta) ** (idx / float(head_dim)))).contiguous()


def apply_rope_neox_mu(
    mu_pre_rope: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
) -> torch.Tensor:
    """Analytically rotate `[H_kv, D]` pre-RoPE mean to token positions `[N]` -> `[N, H_kv, D]` fp32."""
    head_dim = int(mu_pre_rope.shape[-1])
    half = head_dim // 2
    angles = positions.to(device=mu_pre_rope.device, dtype=torch.float32).unsqueeze(-1) * inv_freq.to(
        device=mu_pre_rope.device, dtype=torch.float32
    ).unsqueeze(0)  # [N, D//2]
    cos = torch.cos(angles).unsqueeze(1)  # [N, 1, D//2]
    sin = torch.sin(angles).unsqueeze(1)  # [N, 1, D//2]
    m0 = mu_pre_rope.float()[:, :half].unsqueeze(0)  # [1, H_kv, D//2]
    m1 = mu_pre_rope.float()[:, half:].unsqueeze(0)
    y0 = m0 * cos - m1 * sin
    y1 = m0 * sin + m1 * cos
    return torch.cat([y0, y1], dim=-1)


def james_stein_mu_k_page(
    k_page: torch.Tensor,
    R: Optional[torch.Tensor] = None,
    snr_sq_gate: float = DEFAULT_JS_SNR_SQ_GATE,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Deterministic empirical-Bayes James-Stein shrunk mean for a single physical page.

    Page-local James-Stein shrinkage estimator:
      - `k_page`: `[..., page_tokens, H_kv, D]` OR `[page_tokens, H_kv, D]`
      - Shrinks noisy zero-mean channels (Llama-3.1 RoPE arc) cleanly to 0 (`|mu|/sigma <= sqrt(0.12)`).
      - Preserves strong DC outlier channels (Qwen2.5) with shrinkage weight -> 1.0.
      - Computed strictly from tokens inside the sealed page -> 100% deterministic for cross-tenant APC!
    """
    x = k_page.float()
    tok_dim = -3 if x.ndim >= 3 else 0
    n_tok = max(1, int(x.shape[tok_dim]))
    mu = x.mean(dim=tok_dim)
    var = x.var(dim=tok_dim, unbiased=False)
    snr_sq = (mu * mu) / (var + 1e-8)
    js_w = (1.0 - var / (float(n_tok) * mu * mu + 1e-8)).clamp(0.0, 1.0)
    gate = (snr_sq > float(snr_sq_gate)).to(mu.dtype)
    mu_js = (mu * js_w * gate).contiguous()
    mu_js_rot = torch.matmul(mu_js, R.to(device=mu_js.device, dtype=torch.float32)).contiguous() if R is not None else None
    return mu_js, mu_js_rot


def load_e8_paged_cuda_ext(verbose: bool = False, allow_build: bool = True):
    """Load AOT or cached/JIT CUDA extension `chelated_kv._e8_paged_cuda`."""
    global _PAGED_EXT, _PAGED_EXT_TRIED
    if _PAGED_EXT is not None:
        return _PAGED_EXT

    # 1. Fast-path: load AOT-compiled multi-arch wheel extension (pip install -e ./chelated_kv)
    try:
        from chelated_kv import _e8_paged_cuda as aot_mod  # type: ignore[attr-defined]
        _PAGED_EXT = aot_mod
        return _PAGED_EXT
    except ImportError:
        try:
            import _e8_paged_cuda as aot_mod  # type: ignore[import-not-found]
            _PAGED_EXT = aot_mod
            return _PAGED_EXT
        except ImportError:
            pass

    if not torch.cuda.is_available():
        return None
    if _PAGED_EXT_TRIED and not allow_build:
        return None
    _PAGED_EXT_TRIED = True

    mod_name = "chelated_e8_paged_attn_v4"
    bdir = Path(_get_build_directory(mod_name, verbose=False))
    for ext_suf in (".pyd", ".so"):
        cand = bdir / f"{mod_name}{ext_suf}"
        if cand.exists():
            spec = importlib.util.spec_from_file_location(mod_name, str(cand))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _PAGED_EXT = mod
                return _PAGED_EXT

    if not allow_build:
        return None

    src = Path(__file__).resolve().parent.parent / "csrc" / "e8_paged_attention.cu"
    torch_ver_parts = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2] if p.isdigit())
    cpp_std = "c++20" if torch_ver_parts >= (2, 10) else "c++17"
    extra_cuda = ["-O3", "--use_fast_math", f"-std={cpp_std}"]
    extra_cxx = ["-O3", f"-std={cpp_std}"] if os.name != "nt" else ["/O2", f"/std:{cpp_std}"]
    try:
        _PAGED_EXT = load_cpp_ext(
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
    return _PAGED_EXT


def load_d4_q16_smem_lut_cuda_ext(verbose: bool = False, allow_build: bool = True):
    """Load AOT or cached/JIT CUDA extension `chelated_kv._d4_q16_smem_lut_cuda` (q_len=16 D4 spec-decode verify)."""
    global _D4_Q16_EXT, _D4_Q16_EXT_TRIED
    if _D4_Q16_EXT is not None:
        return _D4_Q16_EXT

    # 1. Fast-path: load AOT-compiled multi-arch wheel extension
    try:
        from chelated_kv import _d4_q16_smem_lut_cuda as aot_mod  # type: ignore[attr-defined]

        _D4_Q16_EXT = aot_mod
        return _D4_Q16_EXT
    except ImportError:
        try:
            import _d4_q16_smem_lut_cuda as aot_mod  # type: ignore[import-not-found]

            _D4_Q16_EXT = aot_mod
            return _D4_Q16_EXT
        except ImportError:
            pass

    if not torch.cuda.is_available():
        return None
    if _D4_Q16_EXT_TRIED and not allow_build:
        return None
    _D4_Q16_EXT_TRIED = True

    mod_name = "chelated_d4_q16_smem_lut_v1"
    bdir = Path(_get_build_directory(mod_name, verbose=False))
    for ext_suf in (".pyd", ".so"):
        cand = bdir / f"{mod_name}{ext_suf}"
        if cand.exists():
            spec = importlib.util.spec_from_file_location(mod_name, str(cand))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _D4_Q16_EXT = mod
                return _D4_Q16_EXT

    if not allow_build:
        return None

    src = Path(__file__).resolve().parent.parent / "csrc" / "d4_q16_smem_lut.cu"
    torch_ver_parts = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2] if p.isdigit())
    cpp_std = "c++20" if torch_ver_parts >= (2, 10) else "c++17"
    extra_cuda = ["-O3", "--use_fast_math", f"-std={cpp_std}"]
    if os.name != "nt":
        extra_cuda.extend(["--expt-relaxed-constexpr", "-Xcompiler", "-fPIC"])
    extra_cxx = ["-O3", f"-std={cpp_std}"] if os.name != "nt" else ["/O2", f"/std:{cpp_std}"]
    try:
        _D4_Q16_EXT = load_cpp_ext(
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
    return _D4_Q16_EXT


def d4_q16_smem_lut_verify(
    q_bhm: torch.Tensor,  # [B, H_kv, M_total, 128] fp16/bf16/fp32 (M_total = G * q_len)
    kv_slab: torch.Tensor,  # [num_blocks, bytes_per_block] uint8
    block_tables: torch.Tensor,  # [B, max_blocks] int32
    context_lens: torch.Tensor,  # [B] int32
    spec: ChelatedE8PageSpec,
    sm_scale: Optional[float] = None,
    res_scale: float = DEFAULT_RES_SCALE_Q4Q2,
    r_lo: float = DEFAULT_R_LO_D4,
    r_hi: float = DEFAULT_R_HI_D4,
    num_splits: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
    force_ref: bool = False,
) -> torch.Tensor:
    """SMEM-LUT `q_len`-amortized D4_ASYM_2P69 block-speculative verification attention.

    Dispatches to the zero-spill Tensor-Core CUDA kernel `chelated_kv._d4_q16_smem_lut_cuda` on
    CUDA (`D=128`, `block_size=64`, `D4_ASYM_2P69`) and falls back to exact dequantized PyTorch
    attention on CPU or when `force_ref=True`.
    """
    if spec.codec_mode != E8CodecMode.D4_ASYM_2P69:
        raise ValueError(f"d4_q16_smem_lut_verify requires D4_ASYM_2P69, got {spec.codec_mode.value}")
    if spec.head_dim != 128:
        raise ValueError(f"d4_q16_smem_lut_verify requires head_dim=128, got {spec.head_dim}")
    if q_bhm.ndim != 4 or int(q_bhm.shape[1]) != spec.num_kv_heads or int(q_bhm.shape[3]) != 128:
        raise ValueError(
            f"Expected q_bhm shape [B, {spec.num_kv_heads}, M_total, 128], got {tuple(q_bhm.shape)}"
        )

    bsz, h_kv, m_total, head_dim = [int(s) for s in q_bhm.shape]
    scale = float(sm_scale) if sm_scale is not None else (1.0 / math.sqrt(float(head_dim)))
    orig_dtype = q_bhm.dtype
    dev = q_bhm.device

    ext = None
    if not force_ref and q_bhm.is_cuda and kv_slab.is_cuda and spec.block_size == 64:
        ext = load_d4_q16_smem_lut_cuda_ext()

    if ext is not None:
        q_fp16 = q_bhm.to(torch.float16).contiguous()
        bt_i32 = block_tables.to(device=dev, dtype=torch.int32).contiguous()
        cl_i32 = context_lens.to(device=dev, dtype=torch.int32).contiguous()
        _, _, _, lut_d4, lut_q2 = get_d4_tables_v5(dev)

        if num_splits is None:
            max_cl = int(cl_i32.max().item()) if bsz > 0 else 64
            num_splits = max(1, min(32, pick_num_splits_paged(bsz, h_kv, max_cl, device=dev)))
            n_pages = max(1, (max_cl + 63) // 64)
            num_splits = max(1, min(int(num_splits), n_pages))

        dev_idx = int(dev.index or 0)
        skey = (dev_idx, bsz, h_kv, int(num_splits), m_total)
        scratch = _D4_Q16_SCRATCH_CACHE.get(skey)
        if scratch is None:
            mid_o = torch.empty((bsz, h_kv, int(num_splits), m_total, 128), device=dev, dtype=torch.float32)
            mid_lse = torch.empty((bsz, h_kv, int(num_splits), m_total), device=dev, dtype=torch.float32)
            scratch = (mid_o, mid_lse)
            if len(_D4_Q16_SCRATCH_CACHE) >= 32:
                _D4_Q16_SCRATCH_CACHE.pop(next(iter(_D4_Q16_SCRATCH_CACHE)))
            _D4_Q16_SCRATCH_CACHE[skey] = scratch
        mid_o, mid_lse = scratch

        out_fp16 = (
            out
            if (out is not None and out.dtype == torch.float16 and out.is_contiguous() and tuple(out.shape) == (bsz, h_kv, m_total, 128))
            else torch.empty((bsz, h_kv, m_total, 128), device=dev, dtype=torch.float16)
        )
        ext.d4_q16_smem_lut_verify(
            q_fp16,
            kv_slab,
            bt_i32,
            cl_i32,
            lut_d4,
            lut_q2,
            mid_o,
            mid_lse,
            out_fp16,
            int(spec.bytes_per_block),
            int(spec.k_code_off),
            int(spec.k_scale_off),
            int(spec.k_res2_off),
            int(spec.v_code_off),
            int(spec.v_scale_off),
            int(spec.page_mu_k_off),
            float(scale),
            float(res_scale),
            float(r_lo),
            float(r_hi),
        )
        if out is not None and out.data_ptr() != out_fp16.data_ptr():
            out.copy_(out_fp16.to(dtype=out.dtype))
            return out
        return out_fp16.to(dtype=orig_dtype) if out is None else out_fp16

    # Exact CPU / reference fallback using flat-slab dequantization
    out_ref = torch.zeros((bsz, h_kv, m_total, head_dim), device=dev, dtype=torch.float32)
    for b in range(bsz):
        cl = int(context_lens[b].item())
        if cl <= 0:
            continue
        k_dec, v_dec = dequant_paged_kv_flat_slab(
            kv_slab=kv_slab,
            spec=spec,
            block_table_row=block_tables[b],
            tok_start=0,
            tok_end=cl,
            r_lo_v=r_lo,
            r_hi_v=r_hi,
            res_scale_k=res_scale,
            res_scale_v=res_scale,
            use_page_mu_k=(spec.page_mu_k_off >= 0),
        )  # [cl, H_kv, 128]
        k_dec = k_dec.to(torch.float32)
        v_dec = v_dec.to(torch.float32)
        q_b = q_bhm[b].to(torch.float32)  # [H_kv, M_total, 128]
        k_h = k_dec.permute(1, 0, 2)  # [H_kv, cl, 128]
        v_h = v_dec.permute(1, 0, 2)  # [H_kv, cl, 128]
        logits = torch.matmul(q_b, k_h.transpose(-2, -1)) * scale
        probs = torch.softmax(logits, dim=-1)
        out_ref[b] = torch.matmul(probs, v_h)

    res = out_ref.to(dtype=orig_dtype)
    if out is not None:
        out.copy_(res.to(dtype=out.dtype))
        return out
    return res


def pick_num_splits_paged(
    B: int,
    H_kv: int,
    max_seq_len: int,
    device: Optional[torch.device] = None,
    num_sms: Optional[int] = None,
) -> int:
    """Select Split-K partitions scaling cleanly across 16K -> 1M (1,048,576) contexts."""
    if max_seq_len <= 0:
        return 1
    if num_sms is not None:
        n_sm = max(1, int(num_sms))
    elif device is not None and device.type == "cuda" and torch.cuda.is_available():
        n_sm = int(torch.cuda.get_device_properties(device).multi_processor_count)
    else:
        n_sm = 80

    bh = max(1, int(B) * int(H_kv))
    if max_seq_len >= 524_288:
        cta_mult = 8
    elif max_seq_len >= 262_144:
        cta_mult = 6
    else:
        cta_mult = 4
    target_ctas = n_sm * cta_mult
    splits = max(1, (target_ctas + bh - 1) // bh)

    max_splits_by_len = max(1, int(max_seq_len) // 256)
    max_splits_cap = 256 if max_seq_len >= 131_072 else 128
    return int(min(splits, max_splits_by_len, max_splits_cap))


def merge_attention_lse(
    o1: torch.Tensor, lse1: torch.Tensor, o2: torch.Tensor, lse2: torch.Tensor
) -> torch.Tensor:
    """Exact FlashAttention online-softmax merge of two `(output, lse)` pairs (handles -inf cleanly)."""
    m = torch.maximum(lse1, lse2)
    valid1 = torch.isfinite(lse1)
    valid2 = torch.isfinite(lse2)
    safe_m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    w1 = torch.where(valid1, torch.exp(torch.where(valid1, lse1 - safe_m, torch.zeros_like(lse1))), torch.zeros_like(lse1)).unsqueeze(-1)
    w2 = torch.where(valid2, torch.exp(torch.where(valid2, lse2 - safe_m, torch.zeros_like(lse2))), torch.zeros_like(lse2)).unsqueeze(-1)
    return (w1 * o1 + w2 * o2) / (w1 + w2).clamp_min(1e-12)


def merge_attention_lse_pair(
    o1: torch.Tensor, lse1: torch.Tensor, o2: torch.Tensor, lse2: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Online-softmax merge returning BOTH `(merged_o, merged_lse)` for multi-tile prefill."""
    m = torch.maximum(lse1, lse2)
    valid1 = torch.isfinite(lse1)
    valid2 = torch.isfinite(lse2)
    both_inf = ~(valid1 | valid2)
    safe_m = torch.where(both_inf, torch.zeros_like(m), m)
    w1 = torch.where(valid1, torch.exp(torch.where(valid1, lse1 - safe_m, torch.zeros_like(lse1))), torch.zeros_like(lse1))
    w2 = torch.where(valid2, torch.exp(torch.where(valid2, lse2 - safe_m, torch.zeros_like(lse2))), torch.zeros_like(lse2))
    denom = (w1 + w2).clamp_min(1e-12)
    o_out = (w1.unsqueeze(-1) * o1 + w2.unsqueeze(-1) * o2) / denom.unsqueeze(-1)
    lse_out = torch.where(both_inf, torch.full_like(m, float("-inf")), safe_m + torch.log(denom))
    return o_out, lse_out


# ---------------------------------------------------------------------------
# Pure-PyTorch Exact Reference Implementations (MMSE s* + 2-Stage q4+q2)
# ---------------------------------------------------------------------------
def encode_e8_q4_ref(
    x_rot: torch.Tensor,
    use_rad1b: bool = True,
    opt_s: Optional[float] = None,
    r_thr: float = DEFAULT_R_THR,
    r_lo: float = DEFAULT_R_LO,
    r_hi: float = DEFAULT_R_HI,
    use_mmse_scale: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Exact PyTorch FP32 reference Voronoi-E8/q4(+1b) encoder with 0-bit MMSE s* & opt_s=1.12."""
    head_dim = int(x_rot.shape[-1])
    if head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"Unsupported head_dim={head_dim}")
    blocks_per_tok = head_dim // 8
    if opt_s is None:
        opt_s = DEFAULT_OPT_S_RAD if use_rad1b else DEFAULT_OPT_S_Q4Q2

    _, G_inv, a_vec, lut_q4_h2, _ = get_e8_tables_v5(x_rot.device)
    orig_prefix = x_rot.shape[:-1]
    x = x_rot.float().reshape(-1, blocks_per_tok, 8)
    n_vec = x.shape[0]

    blk_sq = x.square().sum(dim=-1)  # [N, M]
    tok_sq = blk_sq.sum(dim=-1)      # [N]
    tok_rms = torch.sqrt(torch.clamp(tok_sq / float(head_dim), min=1e-16))  # [N]
    base_scale = tok_rms * float(opt_s)

    if use_rad1b:
        blk_norm = torch.sqrt(blk_sq) / tok_rms.unsqueeze(-1)
        rbits = (blk_norm > float(r_thr)).to(torch.int64)  # [N, M]
        shifts = torch.arange(blocks_per_tok, device=x.device, dtype=torch.int64)
        rmask_u32 = (rbits << shifts[None, :]).sum(dim=-1)
        rmask_i32 = (
            rmask_u32.to(torch.uint32).view(torch.int32)
            if hasattr(torch, "uint32")
            else rmask_u32.to(torch.int32)
        )
        r_mult = torch.where(rbits.bool(), float(r_hi), float(r_lo))
        s_eff = base_scale.unsqueeze(-1) * r_mult
    else:
        rmask_i32 = None
        r_mult = torch.ones((n_vec, blocks_per_tok), device=x.device, dtype=torch.float32)
        s_eff = base_scale.unsqueeze(-1).expand(n_vec, blocks_per_tok)

    u = x / torch.clamp(s_eff, min=1e-12).unsqueeze(-1)  # [N, M, 8]
    y = _nearest_e8_torch(u)
    q4 = _nearest_e8_torch((y - a_vec[None, None, :]) * 0.25)
    oob = q4.square().sum(dim=-1) > 0.01  # [N, M]

    if bool(oob.any()):
        u_oob = u[oob]
        lo = torch.zeros((u_oob.shape[0], 1), device=x.device, dtype=torch.float32)
        hi = torch.ones((u_oob.shape[0], 1), device=x.device, dtype=torch.float32)
        best_y = torch.zeros_like(u_oob)
        for _ in range(6):
            mid = 0.5 * (lo + hi)
            ym = _nearest_e8_torch(u_oob * mid)
            qm = _nearest_e8_torch((ym - a_vec[None, :]) * 0.25)
            ok = qm.square().sum(dim=-1, keepdim=True) < 0.01
            lo = torch.where(ok, mid, lo)
            hi = torch.where(ok, hi, mid)
            best_y = torch.where(ok, ym, best_y)
        y = y.clone()
        y[oob] = best_y

    coords = torch.round(y @ G_inv).to(torch.int64) & 3  # [N, M, 8]
    c_shifts = torch.arange(0, 16, 2, device=x.device, dtype=torch.int64)
    u16 = (coords << c_shifts[None, None, :]).sum(dim=-1)  # [N, M] in 0..65535
    codes_i16 = u16.to(torch.uint16).view(torch.int16) if hasattr(torch, "uint16") else u16.to(torch.int16)

    if use_mmse_scale:
        # Exact 0-bit MMSE scale refinement s* = (x . y_tilde) / ||y_tilde||^2
        c4_lut = lut_q4_h2[u16].float()  # [N, M, 8]
        y_tilde = c4_lut * r_mult.unsqueeze(-1)
        num = (x * y_tilde).sum(dim=(-2, -1))
        den = (y_tilde * y_tilde).sum(dim=(-2, -1)).clamp_min(1e-12)
        scales_f16 = (num / den).clamp_min(1e-6).to(torch.float16)
    else:
        scales_f16 = base_scale.to(torch.float16)

    codes_i16 = codes_i16.reshape(*orig_prefix, blocks_per_tok).contiguous()
    scales_f16 = scales_f16.reshape(*orig_prefix).contiguous()
    if rmask_i32 is not None:
        rmask_i32 = rmask_i32.reshape(*orig_prefix).contiguous()
    return codes_i16, scales_f16, rmask_i32


def encode_e8_q4_q2_ref(
    x_rot: torch.Tensor,
    opt_s: float = DEFAULT_OPT_S_Q4Q2,
    res_scale: float = DEFAULT_RES_SCALE_Q4Q2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 2-stage Voronoi E8/q4 + E8/q2 encoder (3.125 bpd) with joint MMSE s*."""
    _, _, _, lut_q4_h2, lut_q2_h2 = get_e8_tables_v5(x_rot.device)
    codes_i16, _, _ = encode_e8_q4_ref(
        x_rot, use_rad1b=False, opt_s=opt_s, use_mmse_scale=False
    )
    ones = torch.ones(codes_i16.shape[:-1], device=x_rot.device, dtype=torch.float16)
    c4 = decode_e8_q4_ref(codes_i16, ones, lut_q4_h2, rmask_i32=None)
    x32 = x_rot.float()
    s1 = (
        (x32 * c4).sum(dim=-1, keepdim=True)
        / (c4 * c4).sum(dim=-1, keepdim=True).clamp_min(1e-12)
    ).clamp_min(1e-6)
    res_u = ((x32 - s1 * c4) / (s1 * float(res_scale))).reshape(-1, 8)
    c2 = lut_q2_h2.float()  # [256, 8]
    c2_sq = (c2 * c2).sum(dim=-1)  # [256]

    n_blks = res_u.shape[0]
    rc_flat = torch.empty(n_blks, device=x_rot.device, dtype=torch.uint8)
    step = 65536
    for s0 in range(0, n_blks, step):
        s1_i = min(n_blks, s0 + step)
        dots = torch.matmul(res_u[s0:s1_i], c2.T)
        rc_flat[s0:s1_i] = (c2_sq[None, :] - 2.0 * dots).argmin(dim=-1).to(torch.uint8)
    res2_u8 = rc_flat.reshape(*codes_i16.shape).contiguous()

    c2_dec = c2[res2_u8.to(torch.int64)].reshape(*x32.shape)
    c_tot = c4 + float(res_scale) * c2_dec
    s_star = (
        (x32 * c_tot).sum(dim=-1) / (c_tot * c_tot).sum(dim=-1).clamp_min(1e-12)
    ).clamp_min(1e-6).to(torch.float16).contiguous()
    return codes_i16, s_star, res2_u8


def encode_e8_q4_q2_rad1b_ref(
    x_rot: torch.Tensor,
    opt_s: float = DEFAULT_OPT_S_RAD,
    res_scale: float = DEFAULT_RES_SCALE_Q4Q2,
    r_thr: float = DEFAULT_R_THR,
    r_lo: float = DEFAULT_R_LO,
    r_hi: float = DEFAULT_R_HI,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 2-stage Voronoi E8/q4+rad1b + E8/q2 encoder (52 B/vec @ D=128) with joint MMSE s*."""
    _, _, _, lut_q4_h2, lut_q2_h2 = get_e8_tables_v5(x_rot.device)
    codes_i16, _, rmask_i32 = encode_e8_q4_ref(
        x_rot, use_rad1b=True, opt_s=opt_s, r_thr=r_thr, r_lo=r_lo, r_hi=r_hi, use_mmse_scale=False
    )
    assert rmask_i32 is not None
    blocks_per_tok = int(codes_i16.shape[-1])
    rm = rmask_i32.to(torch.int64) & (0xFFFF if blocks_per_tok <= 16 else 0xFFFFFFFF)
    m_shifts = torch.arange(blocks_per_tok, device=x_rot.device, dtype=torch.int64)
    rbits = ((rm.unsqueeze(-1) >> m_shifts) & 1).bool()  # [..., M]
    r_mult = torch.where(rbits, float(r_hi), float(r_lo)).unsqueeze(-1)  # [..., M, 1]

    ones = torch.ones(codes_i16.shape[:-1], device=x_rot.device, dtype=torch.float16)
    c4_blk = decode_e8_q4_ref(codes_i16, ones, lut_q4_h2, rmask_i32=None).reshape(*codes_i16.shape, 8)
    y1_tilde = (c4_blk * r_mult).reshape(*x_rot.shape)
    x32 = x_rot.float()
    s1 = (
        (x32 * y1_tilde).sum(dim=-1, keepdim=True)
        / (y1_tilde * y1_tilde).sum(dim=-1, keepdim=True).clamp_min(1e-12)
    ).clamp_min(1e-6)
    s1_rm = s1.unsqueeze(-1) * r_mult  # [..., M, 1]
    res_u = ((x32.reshape(*codes_i16.shape, 8) - s1_rm * c4_blk) / (s1_rm * float(res_scale)).clamp_min(1e-12)).reshape(-1, 8)
    c2 = lut_q2_h2.float()
    c2_sq = (c2 * c2).sum(dim=-1)
    n_blks = res_u.shape[0]
    rc_flat = torch.empty(n_blks, device=x_rot.device, dtype=torch.uint8)
    step = 65536
    for s0 in range(0, n_blks, step):
        s1_i = min(n_blks, s0 + step)
        dots = torch.matmul(res_u[s0:s1_i], c2.T)
        rc_flat[s0:s1_i] = (c2_sq[None, :] - 2.0 * dots).argmin(dim=-1).to(torch.uint8)
    res2_u8 = rc_flat.reshape(*codes_i16.shape).contiguous()

    c2_dec_blk = c2[res2_u8.to(torch.int64)]  # [..., M, 8]
    c_tot = ((c4_blk + float(res_scale) * c2_dec_blk) * r_mult).reshape(*x32.shape)
    s_star = (
        (x32 * c_tot).sum(dim=-1) / (c_tot * c_tot).sum(dim=-1).clamp_min(1e-12)
    ).clamp_min(1e-6).to(torch.float16).contiguous()
    return codes_i16, s_star, res2_u8, rmask_i32


def decode_e8_q4_ref(
    codes_i16: torch.Tensor,
    scales_f16: torch.Tensor,
    lut_q4_h2: torch.Tensor,
    rmask_i32: Optional[torch.Tensor] = None,
    r_lo: float = DEFAULT_R_LO,
    r_hi: float = DEFAULT_R_HI,
    res2_u8: Optional[torch.Tensor] = None,
    lut_q2_h2: Optional[torch.Tensor] = None,
    res_scale: float = DEFAULT_RES_SCALE_Q4Q2,
) -> torch.Tensor:
    """Exact FP32 reference decoder supporting radial (int16/int32 rmask) AND 2-stage q4+q2."""
    blocks_per_tok = int(codes_i16.shape[-1])
    head_dim = blocks_per_tok * 8
    u16 = codes_i16.to(torch.int32) & 0xFFFF
    vecs = lut_q4_h2[u16].float()  # [..., M, 8]
    if res2_u8 is not None:
        if lut_q2_h2 is None:
            lut_q2_h2 = get_e8_q2_table(codes_i16.device)
        vecs = vecs + float(res_scale) * lut_q2_h2[res2_u8.to(torch.int64)].float()
    s = scales_f16.float().unsqueeze(-1).unsqueeze(-1)  # [..., 1, 1]
    if rmask_i32 is not None:
        mask_bits = 0xFFFF if rmask_i32.element_size() == 2 else 0xFFFFFFFF
        rm = rmask_i32.to(torch.int64) & mask_bits
        m_shifts = torch.arange(blocks_per_tok, device=codes_i16.device, dtype=torch.int64)
        rbits = ((rm.unsqueeze(-1) >> m_shifts) & 1).bool()  # [..., M]
        r_mult = torch.where(rbits, float(r_hi), float(r_lo)).unsqueeze(-1)
        s = s * r_mult
    return (vecs * s).reshape(*codes_i16.shape[:-1], head_dim)


def encode_d4_q4_ref(
    x_rot: torch.Tensor,
    use_rad1b: bool = True,
    opt_s: Optional[float] = None,
    r_thr: float = DEFAULT_R_THR,
    r_lo: float = DEFAULT_R_LO_D4,
    r_hi: float = DEFAULT_R_HI_D4,
    use_mmse_scale: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Exact PyTorch FP32 reference Voronoi-D4/q4(+1b) encoder (2 x 4D blocks packed per uint16, 2 KB SMEM LUT)."""
    head_dim = int(x_rot.shape[-1])
    if head_dim != 128:
        raise ValueError(f"D4 encoder requires head_dim=128, got {head_dim}")
    if opt_s is None:
        opt_s = DEFAULT_OPT_S_D4_RAD if use_rad1b else DEFAULT_OPT_S_D4_Q4Q2

    _, G4_inv, a4_vec, lut_d4_h2, _ = get_d4_tables_v5(x_rot.device)
    orig_prefix = x_rot.shape[:-1]
    x8 = x_rot.float().reshape(-1, 16, 8)
    n_vec = x8.shape[0]

    blk_sq = x8.square().sum(dim=-1)  # [N, 16]
    tok_sq = blk_sq.sum(dim=-1)
    tok_rms = torch.sqrt(torch.clamp(tok_sq / 128.0, min=1e-16))
    base_scale = tok_rms * float(opt_s)

    if use_rad1b:
        blk_norm = torch.sqrt(blk_sq) / tok_rms.unsqueeze(-1)
        rbits = (blk_norm > float(r_thr)).to(torch.int64)  # [N, 16]
        shifts = torch.arange(16, device=x8.device, dtype=torch.int64)
        rmask_u32 = (rbits << shifts[None, :]).sum(dim=-1)
        rmask_i32 = (
            rmask_u32.to(torch.uint32).view(torch.int32)
            if hasattr(torch, "uint32")
            else rmask_u32.to(torch.int32)
        )
        r_mult = torch.where(rbits.bool(), float(r_hi), float(r_lo))
        s_eff = base_scale.unsqueeze(-1) * r_mult
    else:
        rmask_i32 = None
        r_mult = torch.ones((n_vec, 16), device=x8.device, dtype=torch.float32)
        s_eff = base_scale.unsqueeze(-1).expand(n_vec, 16)

    # Split each 8D block into 2 x 4D D4 sub-blocks sharing the block radial scale
    x4 = x8.reshape(n_vec, 16, 2, 4)
    u4 = x4 / torch.clamp(s_eff, min=1e-12).unsqueeze(-1).unsqueeze(-1)
    y4 = _nearest_d4_torch(u4)
    q4 = _nearest_d4_torch((y4 - a4_vec[None, None, None, :]) * 0.25)
    oob = q4.square().sum(dim=-1) > 0.01

    if bool(oob.any()):
        u_oob = u4[oob]
        lo = torch.zeros((u_oob.shape[0], 1), device=x8.device, dtype=torch.float32)
        hi = torch.ones((u_oob.shape[0], 1), device=x8.device, dtype=torch.float32)
        best_y = torch.zeros_like(u_oob)
        for _ in range(6):
            mid = 0.5 * (lo + hi)
            ym = _nearest_d4_torch(u_oob * mid)
            qm = _nearest_d4_torch((ym - a4_vec[None, :]) * 0.25)
            ok = qm.square().sum(dim=-1, keepdim=True) < 0.01
            lo = torch.where(ok, mid, lo)
            hi = torch.where(ok, hi, mid)
            best_y = torch.where(ok, ym, best_y)
        y4 = y4.clone()
        y4[oob] = best_y

    coords = torch.round(y4 @ G4_inv).to(torch.int64) & 3  # [N, 16, 2, 4]
    c_shifts = torch.tensor([0, 2, 4, 6], device=x8.device, dtype=torch.int64)
    c_u8 = (coords << c_shifts[None, None, None, :]).sum(dim=-1)  # [N, 16, 2] in 0..255
    u16 = c_u8[..., 0] | (c_u8[..., 1] << 8)  # [N, 16]
    codes_i16 = u16.to(torch.uint16).view(torch.int16) if hasattr(torch, "uint16") else u16.to(torch.int16)

    if use_mmse_scale:
        c_lut = lut_d4_h2[c_u8].float().reshape(n_vec, 16, 8)
        y_tilde = c_lut * r_mult.unsqueeze(-1)
        num = (x8 * y_tilde).sum(dim=(-2, -1))
        den = (y_tilde * y_tilde).sum(dim=(-2, -1)).clamp_min(1e-12)
        scales_f16 = (num / den).clamp_min(1e-6).to(torch.float16)
    else:
        scales_f16 = base_scale.to(torch.float16)

    codes_i16 = codes_i16.reshape(*orig_prefix, 16).contiguous()
    scales_f16 = scales_f16.reshape(*orig_prefix).contiguous()
    if rmask_i32 is not None:
        rmask_i32 = rmask_i32.reshape(*orig_prefix).contiguous()
    return codes_i16, scales_f16, rmask_i32


def decode_d4_q4_ref(
    codes_i16: torch.Tensor,
    scales_f16: torch.Tensor,
    lut_d4_h2: torch.Tensor,
    rmask_i32: Optional[torch.Tensor] = None,
    r_lo: float = DEFAULT_R_LO_D4,
    r_hi: float = DEFAULT_R_HI_D4,
    res2_u8: Optional[torch.Tensor] = None,
    lut_d4_q2: Optional[torch.Tensor] = None,
    res_scale: float = DEFAULT_RES_SCALE_Q4Q2,
) -> torch.Tensor:
    """Exact FP32 reference decoder for 2 KB SMEM D4/q4 (+ radial or + 128 B D4/q2 residual)."""
    u16 = codes_i16.to(torch.int32) & 0xFFFF  # [..., 16]
    c0 = u16 & 0xFF
    c1 = (u16 >> 8) & 0xFF
    vecs = torch.cat([lut_d4_h2[c0].float(), lut_d4_h2[c1].float()], dim=-1)  # [..., 16, 8]
    if res2_u8 is not None:
        if lut_d4_q2 is None:
            lut_d4_q2 = get_d4_tables_v5(codes_i16.device)[4]
        r_i = res2_u8.to(torch.int64)
        r0 = r_i & 0x0F
        r1 = (r_i >> 4) & 0x0F
        r_vecs = torch.cat([lut_d4_q2[r0].float(), lut_d4_q2[r1].float()], dim=-1)
        vecs = vecs + float(res_scale) * r_vecs
    s = scales_f16.float().unsqueeze(-1).unsqueeze(-1)
    if rmask_i32 is not None:
        mask_bits = 0xFFFF if rmask_i32.element_size() == 2 else 0xFFFFFFFF
        rm = rmask_i32.to(torch.int64) & mask_bits
        m_shifts = torch.arange(16, device=codes_i16.device, dtype=torch.int64)
        rbits = ((rm.unsqueeze(-1) >> m_shifts) & 1).bool()
        r_mult = torch.where(rbits, float(r_hi), float(r_lo)).unsqueeze(-1)
        s = s * r_mult
    return (vecs * s).reshape(*codes_i16.shape[:-1], 128)


def encode_d4_q4_q2_ref(
    x_rot: torch.Tensor,
    opt_s: float = DEFAULT_OPT_S_D4_Q4Q2,
    res_scale: float = DEFAULT_RES_SCALE_Q4Q2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 2-stage Voronoi D4/q4 + D4/q2 encoder (2 KB + 128 B SMEM, joint MMSE s*)."""
    _, _, _, lut_d4_h2, lut_d4_q2 = get_d4_tables_v5(x_rot.device)
    codes_i16, _, _ = encode_d4_q4_ref(
        x_rot, use_rad1b=False, opt_s=opt_s, use_mmse_scale=False
    )
    ones = torch.ones(codes_i16.shape[:-1], device=x_rot.device, dtype=torch.float16)
    c4 = decode_d4_q4_ref(codes_i16, ones, lut_d4_h2, rmask_i32=None)
    x32 = x_rot.float()
    s1 = (
        (x32 * c4).sum(dim=-1, keepdim=True)
        / (c4 * c4).sum(dim=-1, keepdim=True).clamp_min(1e-12)
    ).clamp_min(1e-6)
    res_u = ((x32 - s1 * c4) / (s1 * float(res_scale))).reshape(-1, 4)
    c2 = lut_d4_q2.float()  # [16, 4]
    c2_sq = (c2 * c2).sum(dim=-1)  # [16]
    dots = torch.matmul(res_u, c2.T)
    r_idx = (c2_sq[None, :] - 2.0 * dots).argmin(dim=-1).reshape(*codes_i16.shape, 2)
    res2_u8 = ((r_idx[..., 0] & 0x0F) | ((r_idx[..., 1] & 0x0F) << 4)).to(torch.uint8).contiguous()

    c2_dec = c2[r_idx].reshape(*x32.shape)
    c_tot = c4 + float(res_scale) * c2_dec
    s_star = (
        (x32 * c_tot).sum(dim=-1) / (c_tot * c_tot).sum(dim=-1).clamp_min(1e-12)
    ).clamp_min(1e-6).to(torch.float16).contiguous()
    return codes_i16, s_star, res2_u8


def encode_d4_q4_q2_rad1b_ref(
    x_rot: torch.Tensor,
    opt_s: float = DEFAULT_OPT_S_D4_RAD,
    res_scale: float = DEFAULT_RES_SCALE_Q4Q2,
    r_thr: float = DEFAULT_R_THR,
    r_lo: float = DEFAULT_R_LO_D4,
    r_hi: float = DEFAULT_R_HI_D4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 2-stage Voronoi D4/q4+rad1b + D4/q2 encoder (52 B/vec @ D=128, 2 KB + 128 B SMEM, joint MMSE s*)."""
    _, _, _, lut_d4_h2, lut_d4_q2 = get_d4_tables_v5(x_rot.device)
    codes_i16, _, rmask_i32 = encode_d4_q4_ref(
        x_rot, use_rad1b=True, opt_s=opt_s, r_thr=r_thr, r_lo=r_lo, r_hi=r_hi, use_mmse_scale=False
    )
    assert rmask_i32 is not None
    rm = rmask_i32.to(torch.int64) & 0xFFFF
    m_shifts = torch.arange(16, device=x_rot.device, dtype=torch.int64)
    rbits = ((rm.unsqueeze(-1) >> m_shifts) & 1).bool()  # [..., 16]
    r_mult = torch.where(rbits, float(r_hi), float(r_lo)).unsqueeze(-1)  # [..., 16, 1]

    ones = torch.ones(codes_i16.shape[:-1], device=x_rot.device, dtype=torch.float16)
    c4_blk = decode_d4_q4_ref(codes_i16, ones, lut_d4_h2, rmask_i32=None).reshape(*codes_i16.shape, 8)
    y1_tilde = (c4_blk * r_mult).reshape(*x_rot.shape)
    x32 = x_rot.float()
    s1 = (
        (x32 * y1_tilde).sum(dim=-1, keepdim=True)
        / (y1_tilde * y1_tilde).sum(dim=-1, keepdim=True).clamp_min(1e-12)
    ).clamp_min(1e-6)
    s1_rm = s1.unsqueeze(-1) * r_mult  # [..., 16, 1]
    res_u = ((x32.reshape(*codes_i16.shape, 8) - s1_rm * c4_blk) / (s1_rm * float(res_scale)).clamp_min(1e-12)).reshape(-1, 4)
    c2 = lut_d4_q2.float()
    c2_sq = (c2 * c2).sum(dim=-1)
    dots = torch.matmul(res_u, c2.T)
    r_idx = (c2_sq[None, :] - 2.0 * dots).argmin(dim=-1).reshape(*codes_i16.shape, 2)
    res2_u8 = ((r_idx[..., 0] & 0x0F) | ((r_idx[..., 1] & 0x0F) << 4)).to(torch.uint8).contiguous()

    c2_dec_blk = c2[r_idx].reshape(*codes_i16.shape, 8)
    c_tot = ((c4_blk + float(res_scale) * c2_dec_blk) * r_mult).reshape(*x32.shape)
    s_star = (
        (x32 * c_tot).sum(dim=-1) / (c_tot * c_tot).sum(dim=-1).clamp_min(1e-12)
    ).clamp_min(1e-6).to(torch.float16).contiguous()
    return codes_i16, s_star, res2_u8, rmask_i32


def _store_rmask_into_view(target_view: torch.Tensor, phys_blks: torch.Tensor, blk_offs: torch.Tensor, rm_i32: torch.Tensor) -> None:
    if target_view.element_size() == 2:
        u16 = (rm_i32.to(torch.int64) & 0xFFFF)
        rm_i16 = u16.to(torch.uint16).view(torch.int16) if hasattr(torch, "uint16") else u16.to(torch.int16)
        target_view[phys_blks, blk_offs] = rm_i16
    else:
        target_view[phys_blks, blk_offs] = rm_i32.to(target_view.dtype)


def reshape_and_cache_e8_ref(
    key_rot: torch.Tensor,
    value_rot: torch.Tensor,
    k_code_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    v_code_cache: torch.Tensor,
    v_scale_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    use_rad1b: bool = True,
    k_rmask_cache: Optional[torch.Tensor] = None,
    v_rmask_cache: Optional[torch.Tensor] = None,
    opt_s: Optional[float] = None,
    r_thr: float = DEFAULT_R_THR,
    r_lo: float = DEFAULT_R_LO,
    r_hi: float = DEFAULT_R_HI,
    k_res2_cache: Optional[torch.Tensor] = None,
    v_res2_cache: Optional[torch.Tensor] = None,
    res_scale_k: float = DEFAULT_RES_SCALE_Q4Q2,
    res_scale_v: float = DEFAULT_RES_SCALE_Q4Q2,
    page_k_absmax: Optional[torch.Tensor] = None,
    is_d4: bool = False,
) -> None:
    """Pure-PyTorch reference matching v4 `reshape_and_cache_e8_cuda` (E8 & D4, independent K/V radial & q2 + k_absmax)."""
    if key_rot.shape[0] == 0:
        return
    num_blocks = int(k_code_cache.shape[0])
    block_size = int(k_code_cache.shape[1])
    total_slots = num_blocks * block_size
    valid_mask = (slot_mapping >= 0) & (slot_mapping < total_slots)
    if not bool(valid_mask.any()):
        return

    valid_slots = slot_mapping[valid_mask].to(torch.int64)
    phys_blks = valid_slots // block_size
    blk_offs = valid_slots % block_size
    k_valid = key_rot[valid_mask]
    v_valid = value_rot[valid_mask]

    if page_k_absmax is not None:
        tok_absmax = k_valid.float().abs().amax(dim=-1)  # [N_valid, H_kv]
        idx_exp = phys_blks.unsqueeze(-1).expand_as(tok_absmax)
        page_k_absmax.scatter_reduce_(0, idx_exp, tok_absmax, reduce="amax", include_self=True)

    k_has_res = k_res2_cache is not None
    v_has_res = v_res2_cache is not None
    k_has_rad = bool(use_rad1b and (k_rmask_cache is not None))
    v_has_rad = bool(use_rad1b and (v_rmask_cache is not None))

    if is_d4:
        if k_has_res and k_has_rad:
            kc, ks, kr2, krm = encode_d4_q4_q2_rad1b_ref(
                k_valid, opt_s=DEFAULT_OPT_S_D4_RAD, res_scale=res_scale_k, r_thr=r_thr, r_lo=r_lo, r_hi=r_hi
            )
        elif k_has_res:
            kc, ks, kr2 = encode_d4_q4_q2_ref(k_valid, opt_s=DEFAULT_OPT_S_D4_Q4Q2, res_scale=res_scale_k)
            krm = None
        else:
            kc, ks, krm = encode_d4_q4_ref(
                k_valid, use_rad1b=k_has_rad, opt_s=opt_s, r_thr=r_thr, r_lo=r_lo, r_hi=r_hi
            )
            kr2 = None
        if v_has_res and v_has_rad:
            vc, vs, vr2, vrm = encode_d4_q4_q2_rad1b_ref(
                v_valid, opt_s=DEFAULT_OPT_S_D4_RAD, res_scale=res_scale_v, r_thr=r_thr, r_lo=r_lo, r_hi=r_hi
            )
        elif v_has_res:
            vc, vs, vr2 = encode_d4_q4_q2_ref(v_valid, opt_s=DEFAULT_OPT_S_D4_Q4Q2, res_scale=res_scale_v)
            vrm = None
        else:
            vc, vs, vrm = encode_d4_q4_ref(
                v_valid, use_rad1b=v_has_rad, opt_s=opt_s, r_thr=r_thr, r_lo=r_lo, r_hi=r_hi
            )
            vr2 = None
    else:
        if k_has_res and k_has_rad:
            kc, ks, kr2, krm = encode_e8_q4_q2_rad1b_ref(
                k_valid, opt_s=DEFAULT_OPT_S_RAD, res_scale=res_scale_k, r_thr=r_thr, r_lo=r_lo, r_hi=r_hi
            )
        elif k_has_res:
            kc, ks, kr2 = encode_e8_q4_q2_ref(k_valid, opt_s=DEFAULT_OPT_S_Q4Q2, res_scale=res_scale_k)
            krm = None
        else:
            kc, ks, krm = encode_e8_q4_ref(
                k_valid, use_rad1b=k_has_rad, opt_s=opt_s, r_thr=r_thr, r_lo=r_lo, r_hi=r_hi
            )
            kr2 = None

        if v_has_res and v_has_rad:
            vc, vs, vr2, vrm = encode_e8_q4_q2_rad1b_ref(
                v_valid, opt_s=DEFAULT_OPT_S_RAD, res_scale=res_scale_v, r_thr=r_thr, r_lo=r_lo, r_hi=r_hi
            )
        elif v_has_res:
            vc, vs, vr2 = encode_e8_q4_q2_ref(v_valid, opt_s=DEFAULT_OPT_S_Q4Q2, res_scale=res_scale_v)
            vrm = None
        else:
            vc, vs, vrm = encode_e8_q4_ref(
                v_valid, use_rad1b=v_has_rad, opt_s=opt_s, r_thr=r_thr, r_lo=r_lo, r_hi=r_hi
            )
            vr2 = None

    k_code_cache[phys_blks, blk_offs] = kc
    k_scale_cache[phys_blks, blk_offs] = ks
    v_code_cache[phys_blks, blk_offs] = vc
    v_scale_cache[phys_blks, blk_offs] = vs
    if k_has_rad and k_rmask_cache is not None and krm is not None:
        _store_rmask_into_view(k_rmask_cache, phys_blks, blk_offs, krm)
    if v_has_rad and v_rmask_cache is not None and vrm is not None:
        _store_rmask_into_view(v_rmask_cache, phys_blks, blk_offs, vrm)
    if k_has_res and k_res2_cache is not None and kr2 is not None:
        k_res2_cache[phys_blks, blk_offs] = kr2
    if v_has_res and v_res2_cache is not None and vr2 is not None:
        v_res2_cache[phys_blks, blk_offs] = vr2


def e8_paged_attention_ref(
    q_rot: torch.Tensor,
    k_code_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    v_code_cache: torch.Tensor,
    v_scale_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    q_bias: Optional[torch.Tensor] = None,
    k_rmask_cache: Optional[torch.Tensor] = None,
    v_rmask_cache: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    r_lo_k: float = DEFAULT_R_LO,
    r_hi_k: float = DEFAULT_R_HI,
    r_lo_v: float = DEFAULT_R_LO,
    r_hi_v: float = DEFAULT_R_HI,
    logits_soft_cap: float = 0.0,
    sliding_window: int = 0,
    start_offset: int = 0,
    k_res2_cache: Optional[torch.Tensor] = None,
    v_res2_cache: Optional[torch.Tensor] = None,
    res_scale_k: float = DEFAULT_RES_SCALE_Q4Q2,
    res_scale_v: float = DEFAULT_RES_SCALE_Q4Q2,
    page_mu_k_rot: Optional[torch.Tensor] = None,
    start_offsets: Optional[torch.Tensor] = None,
    is_d4: bool = False,
    static_pre_rope_mu_k: Optional[torch.Tensor] = None,
    rope_inv_freq: Optional[torch.Tensor] = None,
    R_for_pre_rope: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference paged attention (E8 & D4, independent K/V radial & q2, page-local mu_k_rot, per-seq start_offsets)."""
    B, H_kv, G_ACT, head_dim = q_rot.shape
    block_size = int(k_code_cache.shape[1])
    device = q_rot.device
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(float(head_dim))
    if q_bias is None:
        q_bias = torch.zeros((B, H_kv, G_ACT), device=device, dtype=torch.float32)

    if is_d4:
        _, _, _, lut_base, lut_q2 = get_d4_tables_v5(device)
    else:
        _, _, _, lut_base, lut_q2 = get_e8_tables_v5(device)
    out = torch.zeros((B, H_kv, G_ACT, head_dim), device=device, dtype=torch.float32)
    out_lse = torch.full((B, H_kv, G_ACT), float("-inf"), device=device, dtype=torch.float32)

    for b in range(B):
        seq_len = int(context_lens[b].item())
        s_off = int(start_offsets[b].item()) if start_offsets is not None else int(start_offset)
        seq_begin = max(0, s_off)
        if sliding_window > 0 and seq_len > sliding_window:
            seq_begin = max(seq_begin, seq_len - int(sliding_window))
        if seq_len <= seq_begin:
            continue
        n_blks = (seq_len + block_size - 1) // block_size
        phys_blks = block_tables[b, :n_blks].to(torch.int64)

        kc = k_code_cache[phys_blks].reshape(n_blks * block_size, H_kv, head_dim // 8)[seq_begin:seq_len]
        ks = k_scale_cache[phys_blks].reshape(n_blks * block_size, H_kv)[seq_begin:seq_len]
        vc = v_code_cache[phys_blks].reshape(n_blks * block_size, H_kv, head_dim // 8)[seq_begin:seq_len]
        vs = v_scale_cache[phys_blks].reshape(n_blks * block_size, H_kv)[seq_begin:seq_len]

        krm = (
            k_rmask_cache[phys_blks].reshape(n_blks * block_size, H_kv)[seq_begin:seq_len]
            if k_rmask_cache is not None
            else None
        )
        vrm = (
            v_rmask_cache[phys_blks].reshape(n_blks * block_size, H_kv)[seq_begin:seq_len]
            if v_rmask_cache is not None
            else None
        )
        kr2 = (
            k_res2_cache[phys_blks].reshape(n_blks * block_size, H_kv, head_dim // 8)[seq_begin:seq_len]
            if k_res2_cache is not None
            else None
        )
        vr2 = (
            v_res2_cache[phys_blks].reshape(n_blks * block_size, H_kv, head_dim // 8)[seq_begin:seq_len]
            if v_res2_cache is not None
            else None
        )

        if is_d4:
            k_dec = decode_d4_q4_ref(
                kc, ks, lut_base, rmask_i32=krm, r_lo=r_lo_k, r_hi=r_hi_k,
                res2_u8=kr2, lut_d4_q2=lut_q2, res_scale=res_scale_k,
            )
            v_dec = decode_d4_q4_ref(
                vc, vs, lut_base, rmask_i32=vrm, r_lo=r_lo_v, r_hi=r_hi_v,
                res2_u8=vr2, lut_d4_q2=lut_q2, res_scale=res_scale_v,
            )
        else:
            k_dec = decode_e8_q4_ref(
                kc, ks, lut_base, rmask_i32=krm, r_lo=r_lo_k, r_hi=r_hi_k,
                res2_u8=kr2, lut_q2_h2=lut_q2, res_scale=res_scale_k,
            )
            v_dec = decode_e8_q4_ref(
                vc, vs, lut_base, rmask_i32=vrm, r_lo=r_lo_v, r_hi=r_hi_v,
                res2_u8=vr2, lut_q2_h2=lut_q2, res_scale=res_scale_v,
            )
        if page_mu_k_rot is not None:
            pmu = page_mu_k_rot[phys_blks].float()  # [n_blks, H_kv, D]
            pmu_tok = pmu.repeat_interleave(block_size, dim=0)[seq_begin:seq_len]
            k_dec = k_dec + pmu_tok
        elif static_pre_rope_mu_k is not None and rope_inv_freq is not None:
            pos_t = torch.arange(seq_begin, seq_len, device=device, dtype=torch.int64)
            mu_t = apply_rope_neox_mu(static_pre_rope_mu_k, pos_t, rope_inv_freq)  # [L_act, H_kv, D]
            if R_for_pre_rope is not None:
                mu_t = torch.matmul(mu_t, R_for_pre_rope.to(device=device, dtype=torch.float32))
            k_dec = k_dec + mu_t

        q_b = q_rot[b].float()
        logits = (torch.einsum("hgd,lhd->hgl", q_b, k_dec) + q_bias[b].float().unsqueeze(-1)) * float(sm_scale)
        if logits_soft_cap > 0.0:
            cap = float(logits_soft_cap)
            logits = cap * torch.tanh(logits / cap)
        lse_b = torch.logsumexp(logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)
        out[b] = torch.einsum("hgl,lhd->hgd", probs, v_dec)
        out_lse[b] = lse_b

    return out, out_lse


# ---------------------------------------------------------------------------
# Flat-Slab vLLM V1 Public Dispatch Wrappers (CUDA Fast Path + PyTorch Fallback)
# ---------------------------------------------------------------------------
def _default_use_mma_v6() -> bool:
    return os.environ.get("CHELATED_PAGED_USE_MMA_V6", "1").strip().lower() not in ("0", "false", "no")


def compute_page_js_mu_k_flat_slab(
    key_raw: torch.Tensor,
    slot_mapping: torch.Tensor,
    sign_vec: torch.Tensor,
    page_starts: torch.Tensor,
    page_js_starts: torch.Tensor,
    page_ends: torch.Tensor,
    kv_slab: torch.Tensor,
    spec: ChelatedE8PageSpec,
    snr_sq_gate: float = DEFAULT_JS_SNR_SQ_GATE,
    force_ref: bool = False,
) -> bool:
    """Fused single-launch batched prefill James-Stein `page_mu_k_rot` + FWHT128 into flat slab.

    Returns True if executed on GPU via the fused CUDA kernel, False if unavailable (caller may fall back).
    """
    if page_starts.numel() == 0:
        return True
    if force_ref or not key_raw.is_cuda or spec.head_dim != 128 or spec.page_mu_k_off < 0:
        return False
    ext = load_e8_paged_cuda_ext()
    if ext is None or not hasattr(ext, "compute_page_js_mu_k_flat_slab"):
        return False
    ext.compute_page_js_mu_k_flat_slab(
        key_raw.contiguous(),
        slot_mapping.to(torch.int64).contiguous(),
        sign_vec.float().contiguous(),
        page_starts.to(torch.int32).contiguous(),
        page_js_starts.to(torch.int32).contiguous(),
        page_ends.to(torch.int32).contiguous(),
        kv_slab,
        int(spec.block_size),
        int(spec.page_mu_k_off),
        int(spec.page_k_absmax_off),
        float(snr_sq_gate),
    )
    return True


def reshape_and_cache_e8_flat_slab(
    key_rot: torch.Tensor,
    value_rot: torch.Tensor,
    kv_slab: torch.Tensor,
    spec: ChelatedE8PageSpec,
    slot_mapping: torch.Tensor,
    opt_s_k: Optional[float] = None,
    opt_s_v: Optional[float] = None,
    res_scale_k: float = DEFAULT_RES_SCALE_Q4Q2,
    res_scale_v: float = DEFAULT_RES_SCALE_Q4Q2,
    r_thr: float = DEFAULT_R_THR,
    r_lo: Optional[float] = None,
    r_hi: Optional[float] = None,
    force_ref: bool = False,
    sign_vec: Optional[torch.Tensor] = None,
    page_mu_mode: int = 0,
    static_pre_rope_mu_k: Optional[torch.Tensor] = None,
    rope_inv_freq: Optional[torch.Tensor] = None,
    token_positions: Optional[torch.Tensor] = None,
) -> None:
    """Encode rotated (or raw when `sign_vec` is given) K/V tokens directly into a flat `uint8` vLLM V1 KV slab."""
    if key_rot.shape[0] == 0:
        return
    is_d4 = bool(spec.is_d4)
    if opt_s_k is None:
        if is_d4:
            opt_s_k = DEFAULT_OPT_S_D4_RAD if spec.k_has_rad1b else DEFAULT_OPT_S_D4_Q4Q2
        else:
            opt_s_k = DEFAULT_OPT_S_RAD if spec.k_has_rad1b else DEFAULT_OPT_S_Q4Q2
    if opt_s_v is None:
        if is_d4:
            opt_s_v = DEFAULT_OPT_S_D4_RAD if spec.v_has_rad1b else DEFAULT_OPT_S_D4_Q4Q2
        else:
            opt_s_v = DEFAULT_OPT_S_RAD if spec.v_has_rad1b else DEFAULT_OPT_S_Q4Q2
    eff_r_lo = float(r_lo) if r_lo is not None else (DEFAULT_R_LO_D4 if is_d4 else DEFAULT_R_LO)
    eff_r_hi = float(r_hi) if r_hi is not None else (DEFAULT_R_HI_D4 if is_d4 else DEFAULT_R_HI)

    ext = None if (force_ref or not key_rot.is_cuda) else load_e8_paged_cuda_ext()
    if ext is not None and hasattr(ext, "reshape_and_cache_e8_flat_slab"):
        if is_d4:
            _, G_inv, a_vec, _, lut_q2 = get_d4_tables_v5(key_rot.device)
        else:
            _, G_inv, a_vec, _, lut_q2 = get_e8_tables_v5(key_rot.device)
        ext.reshape_and_cache_e8_flat_slab(
            key_rot.contiguous(),
            value_rot.contiguous(),
            kv_slab,
            int(spec.block_size),
            int(spec.k_code_off),
            int(spec.k_scale_off),
            1 if spec.k_packed_scale_rmask else 0,
            int(spec.k_rmask_off),
            int(spec.k_rmask_elem_bytes),
            int(spec.k_res2_off),
            int(spec.v_code_off),
            int(spec.v_scale_off),
            1 if spec.v_packed_scale_rmask else 0,
            int(spec.v_rmask_off),
            int(spec.v_rmask_elem_bytes),
            int(spec.v_res2_off),
            int(spec.page_k_absmax_off),
            slot_mapping.to(torch.int64).contiguous(),
            G_inv,
            a_vec,
            lut_q2 if (spec.k_has_res2 or spec.v_has_res2) else None,
            float(opt_s_k),
            float(opt_s_v),
            bool(spec.k_has_rad1b),
            bool(spec.v_has_rad1b),
            bool(spec.k_has_res2),
            bool(spec.v_has_res2),
            float(res_scale_k),
            float(res_scale_v),
            float(r_thr),
            eff_r_lo,
            eff_r_hi,
            is_d4,
            sign_vec.float().contiguous() if sign_vec is not None else None,
            int(spec.page_mu_k_off),
            int(page_mu_mode),
            static_pre_rope_mu_k.float().contiguous() if static_pre_rope_mu_k is not None else None,
            rope_inv_freq.float().contiguous() if rope_inv_freq is not None else None,
            token_positions.to(torch.int32).contiguous() if token_positions is not None else None,
        )
        return

    views = spec.slice_slab(kv_slab)
    k_in = key_rot
    v_in = value_rot
    if page_mu_mode == 3 and static_pre_rope_mu_k is not None and rope_inv_freq is not None and token_positions is not None:
        mu_t = apply_rope_neox_mu(static_pre_rope_mu_k, token_positions, rope_inv_freq)
        k_in = k_in.float() - mu_t
    if sign_vec is not None:
        H = get_hadamard(spec.head_dim, device=key_rot.device, dtype=torch.float32)
        R = (sign_vec.float()[:, None] * H).contiguous()
        k_in = torch.matmul(k_in.float(), R)
        v_in = torch.matmul(v_in.float(), R)
        if page_mu_mode in (1, 2) and views["page_mu_k_rot"] is not None:
            bs = spec.block_size
            total_slots = int(kv_slab.shape[0]) * bs
            valid = (slot_mapping >= 0) & (slot_mapping < total_slots)
            safe_s = slot_mapping.clamp(0, max(0, total_slots - 1)).to(torch.int64)
            pblk = safe_s // bs
            if page_mu_mode == 1:
                is_start = valid & ((safe_s % bs) == 0)
                cur_pmu = views["page_mu_k_rot"][pblk]
                init_pmu = k_in.to(torch.float16)
                pmu_use = torch.where(is_start[:, None, None], init_pmu, cur_pmu)
                views["page_mu_k_rot"].index_put_((pblk,), pmu_use)
                cur_abs = views["page_k_absmax"][pblk]
                views["page_k_absmax"].index_put_(
                    (pblk,), torch.where(is_start[:, None], torch.zeros_like(cur_abs), cur_abs)
                )
                k_in = k_in - pmu_use.float()
            else:
                k_in = k_in - views["page_mu_k_rot"][pblk].float()

    reshape_and_cache_e8_ref(
        key_rot=k_in,
        value_rot=v_in,
        k_code_cache=views["k_code"],
        k_scale_cache=views["k_scale"],
        v_code_cache=views["v_code"],
        v_scale_cache=views["v_scale"],
        slot_mapping=slot_mapping,
        use_rad1b=(spec.k_has_rad1b or spec.v_has_rad1b),
        k_rmask_cache=views["k_rmask"] if spec.k_has_rad1b else None,
        v_rmask_cache=views["v_rmask"] if spec.v_has_rad1b else None,
        opt_s=opt_s_v if spec.v_has_rad1b else opt_s_k,
        r_thr=r_thr,
        r_lo=eff_r_lo,
        r_hi=eff_r_hi,
        k_res2_cache=views["k_res2"],
        v_res2_cache=views["v_res2"],
        res_scale_k=res_scale_k,
        res_scale_v=res_scale_v,
        page_k_absmax=views["page_k_absmax"],
        is_d4=is_d4,
    )


def decode_prep_kv_fused(
    k_dec: torch.Tensor,
    v_dec: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    sign_vec: torch.Tensor,
    kv_slab: torch.Tensor,
    spec: ChelatedE8PageSpec,
    use_page_mu_k: bool = True,
    sinks_active: bool = True,
    n_sinks: int = 4,
    max_sink_slots: int = 256,
    sink_k_pool: Optional[torch.Tensor] = None,
    sink_v_pool: Optional[torch.Tensor] = None,
    block_sink_slot: Optional[torch.Tensor] = None,
    block_sink_len: Optional[torch.Tensor] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused CUDAGraph-safe decode BOS sink capture + 128-pt FWHT + slot-0 page_mu_k_rot init (E8 & D4)."""
    if not k_dec.is_cuda or int(k_dec.shape[-1]) != 128:
        return None
    ext = load_e8_paged_cuda_ext()
    if ext is None or not hasattr(ext, "e8_decode_prep_kv_fused"):
        return None
    k_rot, v_rot = ext.e8_decode_prep_kv_fused(
        k_dec.contiguous(),
        v_dec.contiguous(),
        slot_mapping.to(torch.int64).contiguous(),
        block_tables.to(torch.int32).contiguous(),
        context_lens.to(torch.int32).contiguous(),
        sign_vec.float().contiguous(),
        kv_slab,
        int(spec.block_size),
        int(spec.page_mu_k_off) if use_page_mu_k else -1,
        int(spec.page_k_absmax_off),
        bool(use_page_mu_k),
        bool(sinks_active),
        int(n_sinks),
        int(max_sink_slots),
        sink_k_pool,
        sink_v_pool,
        block_sink_slot,
        block_sink_len,
    )
    return k_rot, v_rot


def prefill_capture_bf16_sinks_flat_slab(
    k_pre: torch.Tensor,
    v_pre: torch.Tensor,
    slot_mapping: torch.Tensor,
    clear_tok_idx: Optional[torch.Tensor],
    fresh_offs: Optional[torch.Tensor],
    fresh_takes: Optional[torch.Tensor],
    sink_k_pool: torch.Tensor,
    sink_v_pool: torch.Tensor,
    block_sink_slot: torch.Tensor,
    block_sink_len: torch.Tensor,
    sink_slot_owner: Optional[torch.Tensor],
    base_sink_slot: int,
    max_sink_slots: int,
    n_sinks: int,
    block_size: int,
    force_ref: bool = False,
) -> bool:
    """Fused single-launch prefill stale-sink clear + BF16 BOS sink capture (0 host syncs, 0 B spills)."""
    if force_ref or not k_pre.is_cuda:
        return False
    ext = load_e8_paged_cuda_ext()
    if ext is None or not hasattr(ext, "prefill_capture_bf16_sinks_flat_slab"):
        return False
    ext.prefill_capture_bf16_sinks_flat_slab(
        k_pre.contiguous(),
        v_pre.contiguous(),
        slot_mapping.to(torch.int64).contiguous(),
        clear_tok_idx,
        fresh_offs,
        fresh_takes,
        sink_k_pool,
        sink_v_pool,
        block_sink_slot,
        block_sink_len,
        sink_slot_owner,
        int(base_sink_slot),
        int(max_sink_slots),
        int(n_sinks),
        int(block_size),
    )
    return True


def e8_paged_attention_flat_slab(
    q_rot: torch.Tensor,
    kv_slab: torch.Tensor,
    spec: ChelatedE8PageSpec,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    q_bias: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    num_splits: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    r_lo_k: Optional[float] = None,
    r_hi_k: Optional[float] = None,
    r_lo_v: Optional[float] = None,
    r_hi_v: Optional[float] = None,
    res_scale_k: float = DEFAULT_RES_SCALE_Q4Q2,
    res_scale_v: float = DEFAULT_RES_SCALE_Q4Q2,
    logits_soft_cap: float = 0.0,
    sliding_window: int = 0,
    start_offset: int = 0,
    start_offsets: Optional[torch.Tensor] = None,
    use_page_mu_k: bool = True,
    mid_o: Optional[torch.Tensor] = None,
    mid_lse: Optional[torch.Tensor] = None,
    force_ref: bool = False,
    sign_vec: Optional[torch.Tensor] = None,
    use_mma_v6: Optional[bool] = None,
    sink_k_pool: Optional[torch.Tensor] = None,
    sink_v_pool: Optional[torch.Tensor] = None,
    block_sink_slot: Optional[torch.Tensor] = None,
    block_sink_len: Optional[torch.Tensor] = None,
    n_sinks: int = 0,
    static_pre_rope_mu_k: Optional[torch.Tensor] = None,
    rope_inv_freq: Optional[torch.Tensor] = None,
    R_for_pre_rope: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run vLLM V1 Flat-Slab PagedAttention Split-K decode (Paged MMA v6 E8 & 2KB SMEM D4 + Fused FWHT128 + Fused BOS Sinks)."""
    B, H_kv, G_ACT, head_dim = q_rot.shape
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(float(head_dim))

    is_d4 = bool(spec.is_d4)
    eff_r_lo_k = float(r_lo_k) if r_lo_k is not None else (DEFAULT_R_LO_D4 if is_d4 else DEFAULT_R_LO)
    eff_r_hi_k = float(r_hi_k) if r_hi_k is not None else (DEFAULT_R_HI_D4 if is_d4 else DEFAULT_R_HI)
    eff_r_lo_v = float(r_lo_v) if r_lo_v is not None else (DEFAULT_R_LO_D4 if is_d4 else DEFAULT_R_LO)
    eff_r_hi_v = float(r_hi_v) if r_hi_v is not None else (DEFAULT_R_HI_D4 if is_d4 else DEFAULT_R_HI)
    eff_use_mma = _default_use_mma_v6() if use_mma_v6 is None else bool(use_mma_v6)

    ext = None if (force_ref or not q_rot.is_cuda) else load_e8_paged_cuda_ext()
    if ext is not None and hasattr(ext, "e8_paged_attention_flat_slab"):
        if is_d4:
            _, _, _, lut_base, lut_q2 = get_d4_tables_v5(q_rot.device)
        else:
            _, _, _, lut_base, lut_q2 = get_e8_tables_v5(q_rot.device)
        if num_splits is None:
            if max_seq_len is None:
                max_seq_len = int(block_tables.shape[1]) * spec.block_size
            num_splits = pick_num_splits_paged(B, H_kv, max_seq_len, device=q_rot.device)
        out, lse = ext.e8_paged_attention_flat_slab(
            q_rot.float().contiguous(),
            q_bias.float().contiguous() if q_bias is not None else None,
            kv_slab,
            int(spec.block_size),
            int(spec.k_code_off),
            int(spec.k_scale_off),
            1 if spec.k_packed_scale_rmask else 0,
            int(spec.k_rmask_off),
            int(spec.k_rmask_elem_bytes),
            int(spec.k_res2_off),
            int(spec.v_code_off),
            int(spec.v_scale_off),
            1 if spec.v_packed_scale_rmask else 0,
            int(spec.v_rmask_off),
            int(spec.v_rmask_elem_bytes),
            int(spec.v_res2_off),
            int(spec.page_mu_k_off) if use_page_mu_k else -1,
            block_tables.to(torch.int32).contiguous(),
            context_lens.to(torch.int32).contiguous(),
            lut_base,
            lut_q2 if (spec.k_has_res2 or spec.v_has_res2) else None,
            int(num_splits),
            float(sm_scale),
            eff_r_lo_k,
            eff_r_hi_k,
            eff_r_lo_v,
            eff_r_hi_v,
            float(res_scale_k),
            float(res_scale_v),
            float(logits_soft_cap),
            int(sliding_window),
            int(start_offset),
            start_offsets.to(torch.int32).contiguous() if start_offsets is not None else None,
            mid_o.contiguous() if mid_o is not None else None,
            mid_lse.contiguous() if mid_lse is not None else None,
            is_d4,
            sign_vec.float().contiguous() if sign_vec is not None else None,
            eff_use_mma,
            sink_k_pool.contiguous() if (sink_k_pool is not None and n_sinks > 0) else None,
            sink_v_pool.contiguous() if (sink_v_pool is not None and n_sinks > 0) else None,
            block_sink_slot.to(torch.int32).contiguous() if (block_sink_slot is not None and n_sinks > 0) else None,
            block_sink_len.to(torch.int32).contiguous() if (block_sink_len is not None and n_sinks > 0) else None,
            int(n_sinks),
            static_pre_rope_mu_k.float().contiguous() if (static_pre_rope_mu_k is not None and not use_page_mu_k) else None,
            rope_inv_freq.float().contiguous() if (rope_inv_freq is not None and not use_page_mu_k) else None,
        )
        return out, lse

    views = spec.slice_slab(kv_slab)
    q_bias_ref = q_bias if q_bias is not None else torch.zeros((B, H_kv, G_ACT), device=q_rot.device, dtype=torch.float32)
    q_eff = q_rot
    R_ref = None
    if sign_vec is not None:
        H = get_hadamard(head_dim, device=q_rot.device, dtype=torch.float32)
        R_ref = (sign_vec.float()[:, None] * H).contiguous()
        q_eff = torch.matmul(q_rot.float(), R_ref)

    fused_sinks_ref = (
        n_sinks > 0
        and sink_k_pool is not None
        and sink_v_pool is not None
        and block_sink_slot is not None
        and block_sink_len is not None
    )
    eff_start_offsets = start_offsets
    if fused_sinks_ref:
        assert block_sink_slot is not None and block_sink_len is not None
        num_blks_cap = int(block_sink_slot.shape[0])
        pblk0 = block_tables[:, 0].clamp(0, max(0, num_blks_cap - 1)).to(torch.int64)
        s_slots = block_sink_slot[pblk0]
        s_lens = block_sink_len[pblk0]
        cl_i32 = context_lens.to(torch.int32)
        needed = cl_i32.clamp(max=int(n_sinks))
        sink_complete = (s_slots >= 0) & (s_lens >= needed) & (cl_i32 > 0)
        sink_skip = torch.where(sink_complete, needed, torch.zeros_like(cl_i32)).to(torch.int32)
        if eff_start_offsets is not None:
            eff_start_offsets = torch.maximum(eff_start_offsets.to(torch.int32), sink_skip)
        else:
            eff_start_offsets = torch.maximum(torch.full_like(sink_skip, int(start_offset)), sink_skip)

    out, lse = e8_paged_attention_ref(
        q_rot=q_eff,
        k_code_cache=views["k_code"],
        k_scale_cache=views["k_scale"],
        v_code_cache=views["v_code"],
        v_scale_cache=views["v_scale"],
        block_tables=block_tables,
        context_lens=context_lens,
        q_bias=q_bias_ref,
        k_rmask_cache=views["k_rmask"] if spec.k_has_rad1b else None,
        v_rmask_cache=views["v_rmask"] if spec.v_has_rad1b else None,
        sm_scale=sm_scale,
        r_lo_k=eff_r_lo_k,
        r_hi_k=eff_r_hi_k,
        r_lo_v=eff_r_lo_v,
        r_hi_v=eff_r_hi_v,
        logits_soft_cap=logits_soft_cap,
        sliding_window=sliding_window,
        start_offset=start_offset,
        k_res2_cache=views["k_res2"],
        v_res2_cache=views["v_res2"],
        res_scale_k=res_scale_k,
        res_scale_v=res_scale_v,
        page_mu_k_rot=views["page_mu_k_rot"] if (use_page_mu_k and views["page_mu_k_rot"] is not None) else None,
        start_offsets=eff_start_offsets,
        is_d4=is_d4,
        static_pre_rope_mu_k=static_pre_rope_mu_k if not use_page_mu_k else None,
        rope_inv_freq=rope_inv_freq if not use_page_mu_k else None,
        R_for_pre_rope=R_ref if R_ref is not None else R_for_pre_rope,
    )
    if R_ref is not None:
        out = torch.matmul(out, R_ref.T)

    if fused_sinks_ref:
        assert sink_k_pool is not None and sink_v_pool is not None
        max_slot = max(0, int(sink_k_pool.shape[0]) - 1)
        safe_slots = s_slots.clamp(0, max_slot).to(torch.int64)
        ks_b = sink_k_pool[safe_slots, :n_sinks].float().transpose(1, 2)  # [B, H_kv, n_sinks, D]
        vs_b = sink_v_pool[safe_slots, :n_sinks].float().transpose(1, 2)  # [B, H_kv, n_sinks, D]
        logits_s = torch.matmul(q_rot.float(), ks_b.transpose(-2, -1)) * float(sm_scale)
        if logits_soft_cap > 0.0:
            logits_s = float(logits_soft_cap) * torch.tanh(logits_s / float(logits_soft_cap))
        pos = torch.arange(int(n_sinks), device=q_rot.device, dtype=torch.int32).unsqueeze(0)
        win_lo = torch.clamp(cl_i32 - int(sliding_window), min=0) if sliding_window > 0 else torch.zeros_like(cl_i32)
        valid_s = sink_complete.unsqueeze(1) & (pos < sink_skip.unsqueeze(1)) & (pos >= win_lo.unsqueeze(1))
        logits_s = logits_s.masked_fill(~valid_s[:, None, None, :], float("-inf"))
        lse_sink = torch.logsumexp(logits_s, dim=-1)
        row_ok = torch.isfinite(lse_sink)
        safe_lse = torch.where(row_ok, lse_sink, torch.zeros_like(lse_sink)).unsqueeze(-1)
        probs_s = torch.where(
            row_ok.unsqueeze(-1), torch.exp((logits_s - safe_lse).clamp(max=0.0)), torch.zeros_like(logits_s)
        )
        o_sink = torch.matmul(probs_s, vs_b)
        out, lse = merge_attention_lse_pair(out, lse, o_sink, lse_sink)

    return out, lse


def dequant_paged_kv_flat_slab(
    kv_slab: torch.Tensor,
    spec: ChelatedE8PageSpec,
    block_table_row: torch.Tensor,
    tok_start: int,
    tok_end: int,
    r_lo_k: Optional[float] = None,
    r_hi_k: Optional[float] = None,
    r_lo_v: Optional[float] = None,
    r_hi_v: Optional[float] = None,
    res_scale_k: float = DEFAULT_RES_SCALE_Q4Q2,
    res_scale_v: float = DEFAULT_RES_SCALE_Q4Q2,
    use_page_mu_k: bool = True,
    sign_vec: Optional[torch.Tensor] = None,
    R: Optional[torch.Tensor] = None,
    global_mu_k: Optional[torch.Tensor] = None,
    sink_k_pool: Optional[torch.Tensor] = None,
    sink_v_pool: Optional[torch.Tensor] = None,
    block_sink_slot: Optional[torch.Tensor] = None,
    block_sink_len: Optional[torch.Tensor] = None,
    n_sinks: int = 0,
    out_dtype: torch.dtype = torch.bfloat16,
    force_ref: bool = False,
    static_pre_rope_mu_k: Optional[torch.Tensor] = None,
    rope_inv_freq: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU paged dequantization of `[tok_start, tok_end)` for multi-turn APC prefix continuation.

    Runs 100% on GPU via a single fused CUDA kernel (`dequant_paged_kv_flat_slab`) with fused inverse FWHT128,
    `page_mu_k_rot` / global `mu_k`, and zero-sync BF16 BOS sink overlay (ZERO Python loops, ZERO `.item()`!).
    """
    is_d4 = bool(spec.is_d4)
    eff_r_lo_k = float(r_lo_k) if r_lo_k is not None else (DEFAULT_R_LO_D4 if is_d4 else DEFAULT_R_LO)
    eff_r_hi_k = float(r_hi_k) if r_hi_k is not None else (DEFAULT_R_HI_D4 if is_d4 else DEFAULT_R_HI)
    eff_r_lo_v = float(r_lo_v) if r_lo_v is not None else (DEFAULT_R_LO_D4 if is_d4 else DEFAULT_R_LO)
    eff_r_hi_v = float(r_hi_v) if r_hi_v is not None else (DEFAULT_R_HI_D4 if is_d4 else DEFAULT_R_HI)

    ext = None if (force_ref or not kv_slab.is_cuda or spec.head_dim != 128) else load_e8_paged_cuda_ext()
    if ext is not None and hasattr(ext, "dequant_paged_kv_flat_slab"):
        if is_d4:
            _, _, _, lut_base, lut_q2 = get_d4_tables_v5(kv_slab.device)
        else:
            _, _, _, lut_base, lut_q2 = get_e8_tables_v5(kv_slab.device)
        dt_code = 0 if out_dtype == torch.bfloat16 else (1 if out_dtype == torch.float16 else 2)
        k_out, v_out = ext.dequant_paged_kv_flat_slab(
            kv_slab,
            int(spec.block_size),
            int(spec.num_kv_heads),
            int(spec.k_code_off),
            int(spec.k_scale_off),
            1 if spec.k_packed_scale_rmask else 0,
            int(spec.k_res2_off),
            int(spec.v_code_off),
            int(spec.v_scale_off),
            1 if spec.v_packed_scale_rmask else 0,
            int(spec.v_res2_off),
            int(spec.page_mu_k_off) if use_page_mu_k else -1,
            block_table_row.to(torch.int32).contiguous(),
            int(tok_start),
            int(tok_end),
            lut_base,
            lut_q2 if (spec.k_has_res2 or spec.v_has_res2) else None,
            is_d4,
            eff_r_lo_k,
            eff_r_hi_k,
            eff_r_lo_v,
            eff_r_hi_v,
            float(res_scale_k),
            float(res_scale_v),
            sign_vec.float().contiguous() if sign_vec is not None else None,
            global_mu_k.float().contiguous() if (global_mu_k is not None and not use_page_mu_k) else None,
            sink_k_pool.contiguous() if (sink_k_pool is not None and n_sinks > 0) else None,
            sink_v_pool.contiguous() if (sink_v_pool is not None and n_sinks > 0) else None,
            block_sink_slot.to(torch.int32).contiguous() if (block_sink_slot is not None and n_sinks > 0) else None,
            block_sink_len.to(torch.int32).contiguous() if (block_sink_len is not None and n_sinks > 0) else None,
            int(n_sinks),
            int(dt_code),
            static_pre_rope_mu_k.float().contiguous() if (static_pre_rope_mu_k is not None and not use_page_mu_k) else None,
            rope_inv_freq.float().contiguous() if (rope_inv_freq is not None and not use_page_mu_k) else None,
        )
        if sign_vec is None and R is not None:
            k_f = torch.matmul(k_out.float(), R.T)
            if not use_page_mu_k and global_mu_k is not None:
                k_f = k_f + global_mu_k.float().unsqueeze(0)
            v_f = torch.matmul(v_out.float(), R.T)
            # Re-apply BF16 sinks if custom non-FWHT R was multiplied after kernel
            if n_sinks > 0 and tok_start < n_sinks and sink_k_pool is not None and block_sink_slot is not None and block_sink_len is not None:
                pblk0 = int(block_table_row[0].item())
                s_slot = int(block_sink_slot[pblk0].item())
                s_len = int(block_sink_len[pblk0].item())
                if s_slot >= 0 and s_len > 0:
                    hi = min(tok_end, s_len, n_sinks)
                    if hi > tok_start:
                        k_f[: hi - tok_start] = sink_k_pool[s_slot, tok_start:hi].float()
                        v_f[: hi - tok_start] = sink_v_pool[s_slot, tok_start:hi].float()
            k_out = k_f.to(out_dtype)
            v_out = v_f.to(out_dtype)
        return k_out, v_out

    # Pure-PyTorch fallback (CPU or HEAD_DIM in {64, 256} or force_ref)
    views = spec.slice_slab(kv_slab)
    bs = spec.block_size
    b0 = tok_start // bs
    b1 = (tok_end + bs - 1) // bs
    phys_blks = block_table_row[b0:b1].to(torch.int64)
    local_start = tok_start - b0 * bs
    local_end = tok_end - b0 * bs
    n_b = int(phys_blks.shape[0])
    if is_d4:
        _, _, _, lut_base, lut_q2 = get_d4_tables_v5(kv_slab.device)
    else:
        _, _, _, lut_base, lut_q2 = get_e8_tables_v5(kv_slab.device)

    kc = views["k_code"][phys_blks].reshape(n_b * bs, spec.num_kv_heads, spec.head_dim // 8)[local_start:local_end]
    ks = views["k_scale"][phys_blks].reshape(n_b * bs, spec.num_kv_heads)[local_start:local_end]
    vc = views["v_code"][phys_blks].reshape(n_b * bs, spec.num_kv_heads, spec.head_dim // 8)[local_start:local_end]
    vs = views["v_scale"][phys_blks].reshape(n_b * bs, spec.num_kv_heads)[local_start:local_end]
    krm = views["k_rmask"][phys_blks].reshape(n_b * bs, spec.num_kv_heads)[local_start:local_end] if views["k_rmask"] is not None else None
    vrm = views["v_rmask"][phys_blks].reshape(n_b * bs, spec.num_kv_heads)[local_start:local_end] if views["v_rmask"] is not None else None
    kr2 = views["k_res2"][phys_blks].reshape(n_b * bs, spec.num_kv_heads, spec.head_dim // 8)[local_start:local_end] if views["k_res2"] is not None else None
    vr2 = views["v_res2"][phys_blks].reshape(n_b * bs, spec.num_kv_heads, spec.head_dim // 8)[local_start:local_end] if views["v_res2"] is not None else None

    if is_d4:
        k_rot = decode_d4_q4_ref(
            kc, ks, lut_base, rmask_i32=krm, r_lo=eff_r_lo_k, r_hi=eff_r_hi_k,
            res2_u8=kr2, lut_d4_q2=lut_q2, res_scale=res_scale_k,
        )
        v_rot = decode_d4_q4_ref(
            vc, vs, lut_base, rmask_i32=vrm, r_lo=eff_r_lo_v, r_hi=eff_r_hi_v,
            res2_u8=vr2, lut_d4_q2=lut_q2, res_scale=res_scale_v,
        )
    else:
        k_rot = decode_e8_q4_ref(
            kc, ks, lut_base, rmask_i32=krm, r_lo=eff_r_lo_k, r_hi=eff_r_hi_k,
            res2_u8=kr2, lut_q2_h2=lut_q2, res_scale=res_scale_k,
        )
        v_rot = decode_e8_q4_ref(
            vc, vs, lut_base, rmask_i32=vrm, r_lo=eff_r_lo_v, r_hi=eff_r_hi_v,
            res2_u8=vr2, lut_q2_h2=lut_q2, res_scale=res_scale_v,
        )

    if use_page_mu_k and views["page_mu_k_rot"] is not None:
        pmu_rot = views["page_mu_k_rot"][phys_blks].float().repeat_interleave(bs, dim=0)[local_start:local_end]
        k_rot = k_rot + pmu_rot

    R_use = R
    if R_use is None and sign_vec is not None:
        H = get_hadamard(spec.head_dim, device=kv_slab.device, dtype=torch.float32)
        R_use = (sign_vec.float()[:, None] * H).contiguous()

    if R_use is not None:
        k_out = torch.matmul(k_rot, R_use.T)
        v_out = torch.matmul(v_rot, R_use.T)
    else:
        k_out = k_rot
        v_out = v_rot

    if (not use_page_mu_k) and static_pre_rope_mu_k is not None and rope_inv_freq is not None:
        pos_t = torch.arange(tok_start, tok_end, device=kv_slab.device, dtype=torch.int64)
        k_out = k_out + apply_rope_neox_mu(static_pre_rope_mu_k, pos_t, rope_inv_freq)
    elif (not use_page_mu_k) and global_mu_k is not None:
        k_out = k_out + global_mu_k.float().unsqueeze(0)

    if n_sinks > 0 and tok_start < n_sinks and n_b > 0 and sink_k_pool is not None and sink_v_pool is not None and block_sink_slot is not None and block_sink_len is not None:
        pblk0 = int(block_table_row[0].item())
        s_slot = int(block_sink_slot[pblk0].item())
        s_len = int(block_sink_len[pblk0].item())
        if s_slot >= 0 and s_len > 0:
            hi = min(tok_end, s_len, n_sinks)
            if hi > tok_start:
                k_out[: hi - tok_start] = sink_k_pool[s_slot, tok_start:hi].float()
                v_out[: hi - tok_start] = sink_v_pool[s_slot, tok_start:hi].float()

    return k_out.to(out_dtype), v_out.to(out_dtype)


# ---------------------------------------------------------------------------
# Backward-Compatible Tensor-View Dispatch Wrappers (Also Accept Strided Views)
# ---------------------------------------------------------------------------
def _can_dispatch_scale_cache(scale: torch.Tensor, rmask: Optional[torch.Tensor]) -> bool:
    """Return True if scale/rmask view is block-strided contiguous OR packed uint32 (fp16 scale | uint16 rmask)."""
    if scale.stride(-1) == 1:
        return True
    if (
        rmask is not None
        and scale.ndim == 3
        and rmask.ndim == 3
        and scale.dtype == torch.float16
        and rmask.element_size() == 2
        and scale.stride(-1) == 2
        and rmask.stride(-1) == 2
        and scale.stride(0) == rmask.stride(0)
        and rmask.data_ptr() == scale.data_ptr() + 2
    ):
        return True
    return False


def reshape_and_cache_e8(
    key_rot: torch.Tensor,
    value_rot: torch.Tensor,
    k_code_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    v_code_cache: torch.Tensor,
    v_scale_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    use_rad1b: bool = True,
    k_rmask_cache: Optional[torch.Tensor] = None,
    v_rmask_cache: Optional[torch.Tensor] = None,
    opt_s: Optional[float] = None,
    r_thr: float = DEFAULT_R_THR,
    r_lo: float = DEFAULT_R_LO,
    r_hi: float = DEFAULT_R_HI,
    k_res2_cache: Optional[torch.Tensor] = None,
    v_res2_cache: Optional[torch.Tensor] = None,
    res_scale_k: float = DEFAULT_RES_SCALE_Q4Q2,
    res_scale_v: float = DEFAULT_RES_SCALE_Q4Q2,
    page_k_absmax: Optional[torch.Tensor] = None,
    force_ref: bool = False,
) -> None:
    """Encode rotated K/V tokens directly into vLLM paged E8 blocks in-place."""
    if opt_s is None:
        opt_s = DEFAULT_OPT_S_RAD if use_rad1b else DEFAULT_OPT_S_Q4Q2

    ext = None if (force_ref or not key_rot.is_cuda) else load_e8_paged_cuda_ext()
    if (
        ext is not None
        and _can_dispatch_scale_cache(k_scale_cache, k_rmask_cache if use_rad1b else None)
        and _can_dispatch_scale_cache(v_scale_cache, v_rmask_cache if use_rad1b else None)
    ):
        _, G_inv, a_vec, _, lut_q2_h2 = get_e8_tables_v5(key_rot.device)
        any_res = (k_res2_cache is not None) or (v_res2_cache is not None)
        ext.reshape_and_cache_e8(
            key_rot.contiguous(),
            value_rot.contiguous(),
            k_code_cache,
            k_scale_cache,
            v_code_cache,
            v_scale_cache,
            slot_mapping.to(torch.int64).contiguous(),
            G_inv,
            a_vec,
            float(opt_s),
            bool(use_rad1b),
            float(r_thr),
            float(r_lo),
            float(r_hi),
            k_rmask_cache if use_rad1b else None,
            v_rmask_cache if use_rad1b else None,
            k_res2_cache,
            v_res2_cache,
            lut_q2_h2 if any_res else None,
            float(res_scale_k),
            float(res_scale_v),
            page_k_absmax,
        )
        return

    reshape_and_cache_e8_ref(
        key_rot=key_rot,
        value_rot=value_rot,
        k_code_cache=k_code_cache,
        k_scale_cache=k_scale_cache,
        v_code_cache=v_code_cache,
        v_scale_cache=v_scale_cache,
        slot_mapping=slot_mapping,
        use_rad1b=use_rad1b,
        k_rmask_cache=k_rmask_cache,
        v_rmask_cache=v_rmask_cache,
        opt_s=opt_s,
        r_thr=r_thr,
        r_lo=r_lo,
        r_hi=r_hi,
        k_res2_cache=k_res2_cache,
        v_res2_cache=v_res2_cache,
        res_scale_k=res_scale_k,
        res_scale_v=res_scale_v,
        page_k_absmax=page_k_absmax,
    )


def e8_paged_attention(
    q_rot: torch.Tensor,
    k_code_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    v_code_cache: torch.Tensor,
    v_scale_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    q_bias: Optional[torch.Tensor] = None,
    k_rmask_cache: Optional[torch.Tensor] = None,
    v_rmask_cache: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    num_splits: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    r_lo_k: float = DEFAULT_R_LO,
    r_hi_k: float = DEFAULT_R_HI,
    r_lo_v: float = DEFAULT_R_LO,
    r_hi_v: float = DEFAULT_R_HI,
    logits_soft_cap: float = 0.0,
    sliding_window: int = 0,
    start_offset: int = 0,
    mid_o: Optional[torch.Tensor] = None,
    mid_lse: Optional[torch.Tensor] = None,
    k_res2_cache: Optional[torch.Tensor] = None,
    v_res2_cache: Optional[torch.Tensor] = None,
    res_scale_k: float = DEFAULT_RES_SCALE_Q4Q2,
    res_scale_v: float = DEFAULT_RES_SCALE_Q4Q2,
    page_mu_k_rot: Optional[torch.Tensor] = None,
    start_offsets: Optional[torch.Tensor] = None,
    force_ref: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run vLLM PagedAttention Split-K Voronoi-E8 decode (zero `.item()` on CUDA path)."""
    B, H_kv, G_ACT, head_dim = q_rot.shape
    if head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"Unsupported head_dim={head_dim}; supported={SUPPORTED_HEAD_DIMS}")
    if G_ACT not in SUPPORTED_G_ACTS:
        raise ValueError(f"Unsupported G_ACT={G_ACT}; supported={SUPPORTED_G_ACTS}")
    block_size = int(k_code_cache.shape[1])
    if block_size not in SUPPORTED_BLOCK_SIZES:
        raise ValueError(f"Unsupported block_size={block_size}; supported={SUPPORTED_BLOCK_SIZES}")

    if q_bias is None:
        q_bias = torch.zeros((B, H_kv, G_ACT), device=q_rot.device, dtype=torch.float32)
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(float(head_dim))

    ext = None if (force_ref or not q_rot.is_cuda) else load_e8_paged_cuda_ext()
    if ext is not None:
        _, _, _, lut_q4_h2, lut_q2_h2 = get_e8_tables_v5(q_rot.device)
        if num_splits is None:
            if max_seq_len is None:
                # Zero host-device sync: bound by static block_tables capacity
                max_seq_len = int(block_tables.shape[1]) * block_size
            num_splits = pick_num_splits_paged(B, H_kv, max_seq_len, device=q_rot.device)
        any_res = (k_res2_cache is not None) or (v_res2_cache is not None)
        zero_copy_ok = (
            _can_dispatch_scale_cache(k_scale_cache, k_rmask_cache)
            and _can_dispatch_scale_cache(v_scale_cache, v_rmask_cache)
        )
        if zero_copy_ok:
            # Zero-copy dispatch for flat-slab block-strided & packed uint32 (scale|rmask) views
            kc_arg, ks_arg, vc_arg, vs_arg = k_code_cache, k_scale_cache, v_code_cache, v_scale_cache
            krm_arg, vrm_arg = k_rmask_cache, v_rmask_cache
            kr2_arg, vr2_arg = k_res2_cache, v_res2_cache
            pmu_arg = page_mu_k_rot
        else:
            kc_arg = k_code_cache if k_code_cache.is_contiguous() else k_code_cache.contiguous()
            ks_arg = k_scale_cache if k_scale_cache.is_contiguous() else k_scale_cache.contiguous()
            vc_arg = v_code_cache if v_code_cache.is_contiguous() else v_code_cache.contiguous()
            vs_arg = v_scale_cache if v_scale_cache.is_contiguous() else v_scale_cache.contiguous()
            krm_arg = (
                None
                if k_rmask_cache is None
                else (
                    k_rmask_cache
                    if (k_rmask_cache.dtype == torch.int32 and k_rmask_cache.is_contiguous())
                    else (k_rmask_cache.to(torch.int32) & 0xFFFF if k_rmask_cache.dtype == torch.int16 else k_rmask_cache.to(torch.int32)).contiguous()
                )
            )
            vrm_arg = (
                None
                if v_rmask_cache is None
                else (
                    v_rmask_cache
                    if (v_rmask_cache.dtype == torch.int32 and v_rmask_cache.is_contiguous())
                    else (v_rmask_cache.to(torch.int32) & 0xFFFF if v_rmask_cache.dtype == torch.int16 else v_rmask_cache.to(torch.int32)).contiguous()
                )
            )
            kr2_arg = k_res2_cache.contiguous() if k_res2_cache is not None else None
            vr2_arg = v_res2_cache.contiguous() if v_res2_cache is not None else None
            pmu_arg = page_mu_k_rot.contiguous() if page_mu_k_rot is not None else None
        out, lse = ext.e8_paged_attention(
            q_rot.float().contiguous(),
            q_bias.float().contiguous(),
            kc_arg,
            ks_arg,
            vc_arg,
            vs_arg,
            block_tables.to(torch.int32).contiguous(),
            context_lens.to(torch.int32).contiguous(),
            lut_q4_h2,
            int(num_splits),
            float(sm_scale),
            krm_arg,
            vrm_arg,
            float(r_lo_k),
            float(r_hi_k),
            float(r_lo_v),
            float(r_hi_v),
            float(logits_soft_cap),
            int(sliding_window),
            int(start_offset),
            mid_o.contiguous() if mid_o is not None else None,
            mid_lse.contiguous() if mid_lse is not None else None,
            kr2_arg,
            vr2_arg,
            lut_q2_h2 if any_res else None,
            float(res_scale_k),
            float(res_scale_v),
            pmu_arg,
            start_offsets.to(torch.int32).contiguous() if start_offsets is not None else None,
        )
        return out, lse

    return e8_paged_attention_ref(
        q_rot=q_rot,
        k_code_cache=k_code_cache,
        k_scale_cache=k_scale_cache,
        v_code_cache=v_code_cache,
        v_scale_cache=v_scale_cache,
        block_tables=block_tables,
        context_lens=context_lens,
        q_bias=q_bias,
        k_rmask_cache=k_rmask_cache,
        v_rmask_cache=v_rmask_cache,
        sm_scale=sm_scale,
        r_lo_k=r_lo_k,
        r_hi_k=r_hi_k,
        r_lo_v=r_lo_v,
        r_hi_v=r_hi_v,
        logits_soft_cap=logits_soft_cap,
        sliding_window=sliding_window,
        start_offset=start_offset,
        k_res2_cache=k_res2_cache,
        v_res2_cache=v_res2_cache,
        res_scale_k=res_scale_k,
        res_scale_v=res_scale_v,
        page_mu_k_rot=page_mu_k_rot,
        start_offsets=start_offsets,
    )


# ---------------------------------------------------------------------------
# 16K -> 1M (1,048,576) Cache-Size Ladder Memory & Int64 Addressing Budget
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KVMemoryBudget:
    """Exact VRAM & NVMe stripe budget for a paged Voronoi-E8 KV cache configuration."""

    context_len: int
    num_layers: int
    num_kv_heads_total: int
    num_kv_heads_local: int
    tp_size: int
    head_dim: int
    block_size: int
    num_blocks_per_seq: int
    use_rad1b: bool
    bf16_bytes_per_rank: int
    fp8_bytes_per_rank: int
    e8_vram_bytes_per_rank: int
    e8_nvme_stripe_bytes_per_rank: int
    compression_vs_bf16_vram: float
    compression_vs_fp8_nvme: float
    compression_vs_bf16_nvme: float
    max_code_index_per_layer: int
    exceeds_int32_for_batch8: bool
    recommended_splits_b1_80sm: int
    codec_mode: str = "E8_RADIAL_2P25"
    payload_bpd: float = 2.125
    stored_bpd: float = 2.25
    resident_vram_bpd: float = 2.32


def compute_kv_memory_budget(
    context_len: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int = 16,
    use_rad1b: bool = True,
    tp_size: int = 1,
    codec_mode: "E8CodecMode | str | None" = None,
) -> KVMemoryBudget:
    """Compute exact flat-slab VRAM, packed NVMe stripe bytes, and int64 addressing bounds."""
    if head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"Unsupported head_dim={head_dim}")
    if block_size not in SUPPORTED_BLOCK_SIZES:
        raise ValueError(f"Unsupported block_size={block_size}")
    if num_kv_heads % tp_size != 0:
        raise ValueError(f"num_kv_heads={num_kv_heads} must be divisible by tp_size={tp_size}")

    mode = E8CodecMode.coerce(codec_mode, use_rad1b=use_rad1b)
    h_local = num_kv_heads // tp_size
    spec = ChelatedE8PageSpec.build(block_size=block_size, num_kv_heads=h_local, head_dim=head_dim, codec_mode=mode)
    n_blocks = (context_len + block_size - 1) // block_size
    padded_tokens = n_blocks * block_size
    blocks_per_tok = head_dim // 8

    bf16_per_tok_head = 2 * head_dim * 2
    fp8_per_tok_head = 2 * head_dim * 1

    # Packed NVMe stripe bytes per head-tok (exact stored bytes without page padding)
    k_rm_disk = (blocks_per_tok // 8) if mode.k_has_rad1b else 0
    v_rm_disk = (blocks_per_tok // 8) if mode.v_has_rad1b else 0
    k_disk = blocks_per_tok * 2 + 2 + k_rm_disk + (blocks_per_tok if mode.k_has_res2 else 0)
    v_disk = blocks_per_tok * 2 + 2 + v_rm_disk + (blocks_per_tok if mode.v_has_res2 else 0)
    e8_disk_per_tok_head = k_disk + v_disk

    bf16_bytes = num_layers * padded_tokens * h_local * bf16_per_tok_head
    fp8_bytes = num_layers * padded_tokens * h_local * fp8_per_tok_head
    e8_vram_bytes = num_layers * n_blocks * spec.bytes_per_block
    raw_disk = num_layers * padded_tokens * h_local * e8_disk_per_tok_head
    aligned_disk = 4096 + ((raw_disk + 4095) // 4096) * 4096

    max_code_idx = padded_tokens * h_local * blocks_per_tok
    exceeds_int32_b8 = (8 * max_code_idx) > 2_147_483_647

    return KVMemoryBudget(
        context_len=context_len,
        num_layers=num_layers,
        num_kv_heads_total=num_kv_heads,
        num_kv_heads_local=h_local,
        tp_size=tp_size,
        head_dim=head_dim,
        block_size=block_size,
        num_blocks_per_seq=n_blocks,
        use_rad1b=(mode.k_has_rad1b or mode.v_has_rad1b),
        bf16_bytes_per_rank=bf16_bytes,
        fp8_bytes_per_rank=fp8_bytes,
        e8_vram_bytes_per_rank=e8_vram_bytes,
        e8_nvme_stripe_bytes_per_rank=aligned_disk,
        compression_vs_bf16_vram=bf16_bytes / max(1, e8_vram_bytes),
        compression_vs_fp8_nvme=fp8_bytes / max(1, aligned_disk),
        compression_vs_bf16_nvme=bf16_bytes / max(1, aligned_disk),
        max_code_index_per_layer=max_code_idx,
        exceeds_int32_for_batch8=exceeds_int32_b8,
        recommended_splits_b1_80sm=pick_num_splits_paged(1, h_local, context_len, num_sms=80),
        codec_mode=mode.value,
        payload_bpd=spec.payload_bpd,
        stored_bpd=spec.stored_bpd,
        resident_vram_bpd=spec.resident_vram_bpd(seq_len=context_len),
    )
