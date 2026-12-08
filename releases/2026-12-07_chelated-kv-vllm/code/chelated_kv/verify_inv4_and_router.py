"""Standalone CPU/PyTorch mathematical, GQA, and plugin contract verification for chelated_kv."""
from __future__ import annotations

import torch
import chelated_kv
from chelated_kv import apply_inv4_reference_hook, route_model_frozen_15db
from chelated_kv.vllm_plugin import register_vllm_plugin


def verify_all() -> None:
    torch.manual_seed(42)
    # 1. Verify frozen 15.0 dB router decisions across all 3 execution classes & exact boundary
    d_qwen = route_model_frozen_15db("Qwen/Qwen2.5-7B-Instruct", 19.22, head_dim=128, rotary_dim=128, rope_style="neox")
    assert d_qwen.engage_inv4 and d_qwen.recommended_backend == "INV4_FP8_V2"
    assert d_qwen.execution_path == "compiled_cuda_128d_neox"

    d_edge_on = route_model_frozen_15db("edge-15db", 15.0, head_dim=128, rotary_dim=128, rope_style="neox")
    d_edge_off = route_model_frozen_15db("edge-14p999db", 14.999, head_dim=128, rotary_dim=128, rope_style="neox")
    assert d_edge_on.engage_inv4 and not d_edge_off.engage_inv4

    d_glm = route_model_frozen_15db("zai-org/GLM-4-9B-0414", 18.24, head_dim=128, rotary_dim=64, rope_style="interleaved")
    assert d_glm.engage_inv4 and d_glm.execution_path == "pytorch_reference_hook"

    d_yi = route_model_frozen_15db("01-ai/Yi-1.5-9B-Chat-16K", 14.63, head_dim=128, rotary_dim=128, rope_style="neox")
    assert not d_yi.engage_inv4 and d_yi.recommended_backend == "FLASHINFER"

    # 2. Verify Grouped-Query Attention (H_q=4, H_kv=2) partial-interleaved RoPE (D=128, rot=64) FP8 SQNR gain
    q_len, k_len, h_q, h_kv, d, rdim = 8, 64, 4, 2, 128, 64
    q_rot = torch.randn(1, h_q, q_len, d, dtype=torch.float32)
    mu_pre = torch.zeros(1, h_kv, 1, d, dtype=torch.float32)
    mu_pre[..., :16] = 320.0
    r_pre = torch.randn(1, h_kv, k_len, d, dtype=torch.float32) * 1.5
    k_pre = mu_pre + r_pre

    pos = torch.arange(k_len, dtype=torch.float32).unsqueeze(-1)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rdim, 2, dtype=torch.float32) / rdim))
    angles = pos * inv_freq
    cos, sin = torch.cos(angles), torch.sin(angles)

    # 2a. Exact zero-quantization algebraic identity check (< 1e-3 vs FP64 under FP32 trig)
    k_exact, bias_exact = apply_inv4_reference_hook(
        q_rot, k_pre, mu_pre, cos, sin, rotary_dim=rdim, interleaved=True, fp8_scale=None
    )
    recon_exact = torch.einsum("bnqd,bnkd->bnqk", q_rot, k_exact) + bias_exact

    x1, x2 = k_pre[..., :rdim:2], k_pre[..., 1:rdim:2]
    k_true_rot_kv = torch.cat(
        (torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2), k_pre[..., rdim:]),
        dim=-1,
    )
    k_true_rot = k_true_rot_kv.repeat_interleave(h_q // h_kv, dim=1)
    true_logits = torch.einsum("bnqd,bnkd->bnqk", q_rot.double(), k_true_rot.double()).float()
    algebraic_err = (recon_exact - true_logits).abs().max().item()
    assert algebraic_err < 1.0e-3, f"Expected sub-1e-3 algebraic RoPE fold error, got {algebraic_err}"

    # 2b. FP8 quantized centered vs uncentered GQA comparison
    k_res_deq, bias_logits = apply_inv4_reference_hook(
        q_rot, k_pre, mu_pre, cos, sin, rotary_dim=rdim, interleaved=True, fp8_scale=0.1
    )
    recon_logits = torch.einsum("bnqd,bnkd->bnqk", q_rot, k_res_deq) + bias_logits
    uncentered_fp8 = k_true_rot.to(torch.float8_e4m3fn).float()
    uncentered_logits = torch.einsum("bnqd,bnkd->bnqk", q_rot, uncentered_fp8)

    centered_err = (recon_logits - true_logits).abs().max().item()
    uncentered_err = (uncentered_logits - true_logits).abs().max().item()
    assert centered_err < uncentered_err * 0.05, f"Expected >20x error reduction: {centered_err} vs {uncentered_err}"

    # 3. Verify vLLM plugin registration contract (truthful flags + strict=True enforcement)
    reg_non_strict = register_vllm_plugin(strict=False)
    assert "inv4_fp8_v2_registered" in reg_non_strict and "chelated_e8_paged_registered" in reg_non_strict
    try:
        import vllm  # noqa: F401
    except ImportError:
        assert reg_non_strict["inv4_fp8_v2_registered"] is False
        assert reg_non_strict["chelated_e8_paged_registered"] is False
        raised = False
        try:
            register_vllm_plugin(strict=True)
        except ImportError:
            raised = True
        assert raised, "register_vllm_plugin(strict=True) must raise ImportError when vLLM is absent."

    print(
        f"PASS: chelated_kv v{chelated_kv.__version__} verified "
        f"(GQA algebraic err={algebraic_err:.2e}, FP8 centered err={centered_err:.4f} vs uncentered={uncentered_err:.4f})."
    )


if __name__ == "__main__":
    verify_all()
