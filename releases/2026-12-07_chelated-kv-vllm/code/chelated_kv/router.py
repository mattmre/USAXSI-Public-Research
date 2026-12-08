"""Frozen 15.0 dB Peak-Layer FP8 SQNR Router for Pre-RoPE Key-Phase Correction.

Implements the frozen out-of-sample routing criterion evaluated across 15 unseen models
spanning 13 architecture families:
  Engage INV4_FP8_V2 iff peak per-layer FP8 Key SQNR gain >= 15.0 dB on 4,096 calibration tokens,
  otherwise bypass to native FlashInfer FP8.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

FROZEN_PEAK_SQNR_THRESHOLD_DB: float = 15.0


@dataclass(frozen=True)
class FrozenRoutingDecision:
    model_id: str
    peak_layer_sqnr_gain_db: float
    engage_inv4: bool
    recommended_backend: str
    execution_path: str
    head_dim: int
    rotary_dim: int
    rope_style: str


def compute_fp8_sqnr_gain_db(
    uncentered_sqnr_db_per_layer: Sequence[float],
    centered_sqnr_db_per_layer: Sequence[float],
) -> tuple[float, list[float]]:
    """Return (peak_layer_gain_db, per_layer_gains_db)."""
    if len(uncentered_sqnr_db_per_layer) != len(centered_sqnr_db_per_layer):
        raise ValueError("Layer count mismatch between uncentered and centered SQNR arrays.")
    if not uncentered_sqnr_db_per_layer:
        raise ValueError("At least one attention layer is required.")
    gains = [float(c) - float(u) for u, c in zip(uncentered_sqnr_db_per_layer, centered_sqnr_db_per_layer)]
    return max(gains), gains


def route_model_frozen_15db(
    model_id: str,
    peak_layer_sqnr_gain_db: float,
    *,
    head_dim: int = 128,
    rotary_dim: int = 128,
    rope_style: str = "neox",
    threshold_db: float = FROZEN_PEAK_SQNR_THRESHOLD_DB,
) -> FrozenRoutingDecision:
    """Apply the frozen >= 15.0 dB peak-layer SQNR decision rule."""
    engage = float(peak_layer_sqnr_gain_db) >= float(threshold_db)
    native_cuda = (int(head_dim) == 128) and (int(rotary_dim) == 128) and (rope_style.lower() == "neox")
    if not engage:
        backend = "FLASHINFER"
        exec_path = "native_flashinfer_fp8"
    elif native_cuda:
        backend = "INV4_FP8_V2"
        exec_path = "compiled_cuda_128d_neox"
    else:
        backend = "INV4_REFERENCE_HOOK"
        exec_path = "pytorch_reference_hook"
    return FrozenRoutingDecision(
        model_id=model_id,
        peak_layer_sqnr_gain_db=float(peak_layer_sqnr_gain_db),
        engage_inv4=engage,
        recommended_backend=backend,
        execution_path=exec_path,
        head_dim=int(head_dim),
        rotary_dim=int(rotary_dim),
        rope_style=rope_style.lower(),
    )
