# Copyright (c) MLLM Team.
# Licensed under the MIT License.
"""Calibration-aware GPTQ and AWQ weight quantization for mllm KleidiAI W4A32.

Produces exact (int8 qweight in [-8, 7], uint16 BF16 scales) pairs targeting
KleidiAI's `qsi4c32p` (block-32 symmetric INT4 + BF16 scales) layout with
zero runtime kernel overhead on ARM64 CPUs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..spinquant.rotation import apply_quarot_r1_r2

BLOCK_SIZE = 32


@dataclass
class PreQuantizedKaiTensor:
    """Pre-quantized block-32 symmetric INT4 weight ready for KleidiAI qsi4c32p packing."""

    qweight: np.ndarray  # int8 [out_channels, in_channels], values in [-8, 7]
    bf16_scales: np.ndarray  # uint16 [out_channels, in_channels // 32], raw BF16 bits
    bias: Optional[np.ndarray] = None  # optional float32 [out_channels]


@dataclass
class PreQuantizedKaiAsymTensor:
    """Pre-quantized block-32 asymmetric INT4 weight ready for KleidiAI qai4c32p packing.

    Dequantization contract: w_deq = q * scale + offset (with q in [-8, 7], offset = -zp * scale).
    """

    qweight: np.ndarray  # int8 [out_channels, in_channels], values in [-8, 7]
    scales: np.ndarray  # float32 [out_channels, in_channels // 32]
    offsets: np.ndarray  # float32 [out_channels, in_channels // 32]
    bias: Optional[np.ndarray] = None  # optional float32 [out_channels]


def fp32_to_bf16_bits_rne(x: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even FP32 -> uint16 raw BF16 bit representation."""
    return x.to(torch.bfloat16).view(torch.uint16)


def bf16_bits_to_fp32(bits_u16: torch.Tensor) -> torch.Tensor:
    """Exact FP32 value represented by raw uint16 BF16 bits."""
    return bits_u16.view(torch.bfloat16).to(torch.float32)


@torch.no_grad()
def quantize_block32_mse_rne(
    weight: torch.Tensor,
    grid_steps: int = 13,
    min_ratio: float = 0.76,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Block-32 symmetric INT4 quantizer with MSE clipping and RNE BF16 scale awareness.

    Returns:
        (q_int8 [N, K], scales_u16 [N, K // 32], dequant_f32 [N, K])
    """
    N, K = weight.shape
    if K % BLOCK_SIZE != 0:
        raise ValueError(f"in_channels={K} must be divisible by {BLOCK_SIZE}")
    wf = weight.float().reshape(N, K // BLOCK_SIZE, BLOCK_SIZE)
    absmax = wf.abs().amax(dim=-1, keepdim=True)
    idx = wf.abs().argmax(dim=-1, keepdim=True)
    signed_max = wf.gather(-1, idx)
    # Match the -8 bin to the largest-magnitude element's sign (same convention as KleidiAI)
    sign_dir = torch.where(signed_max >= 0, -1.0, 1.0)

    best_err = torch.full(
        (N, K // BLOCK_SIZE, 1), float("inf"), device=weight.device, dtype=torch.float32
    )
    best_q = torch.zeros_like(wf)
    best_s_u16 = torch.zeros(
        (N, K // BLOCK_SIZE, 1), device=weight.device, dtype=torch.uint16
    )
    best_s_f32 = torch.zeros(
        (N, K // BLOCK_SIZE, 1), device=weight.device, dtype=torch.float32
    )

    for ratio in torch.linspace(min_ratio, 1.0, grid_steps, device=weight.device):
        s_raw = sign_dir * (absmax * ratio) / 8.0
        s_u16 = fp32_to_bf16_bits_rne(s_raw)
        s_f32 = bf16_bits_to_fp32(s_u16)
        inv_s = torch.where(s_f32 != 0, 1.0 / s_f32, torch.zeros_like(s_f32))
        q = torch.clamp(torch.round(wf * inv_s), -8.0, 7.0)
        err = (wf - q * s_f32).pow(2).sum(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_q = torch.where(better, q, best_q)
        best_s_u16 = torch.where(better, s_u16, best_s_u16)
        best_s_f32 = torch.where(better, s_f32, best_s_f32)

    deq = (best_q * best_s_f32).reshape(N, K)
    return best_q.to(torch.int8).reshape(N, K), best_s_u16.squeeze(-1), deq


@torch.no_grad()
def quantize_block32_asym_mse_f32(
    weight: torch.Tensor,
    grid_steps: int = 13,
    min_ratio: float = 0.76,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Block-32 asymmetric INT4 quantizer with FP32 scale and zero-preserving integer zero-point.

    Uses an integer unsigned zero-point ``zp_u in [0, 15]`` mapped to KleidiAI's
    signed-nibble contract ``w_deq = q * scale + offset`` with ``q in [-8, 7]`` and
    ``offset = (8 - zp_u) * scale``.  Ensuring ``0.0`` lands on an exact quantization
    bin avoids systematic bias around the weight distribution mode during GPTQ.

    Returns:
        (q_int8 [N, K], scales_f32 [N, K // 32], offsets_f32 [N, K // 32], dequant_f32 [N, K])
    """
    N, K = weight.shape
    if K % BLOCK_SIZE != 0:
        raise ValueError(f"in_channels={K} must be divisible by {BLOCK_SIZE}")
    wf = weight.float().reshape(N, K // BLOCK_SIZE, BLOCK_SIZE)
    min_v = wf.amin(dim=-1, keepdim=True)
    max_v = wf.amax(dim=-1, keepdim=True)
    center = 0.5 * (max_v + min_v)
    half = 0.5 * (max_v - min_v)

    best_err = torch.full(
        (N, K // BLOCK_SIZE, 1), float("inf"), device=weight.device, dtype=torch.float32
    )
    best_q = torch.zeros_like(wf)
    best_s = torch.zeros((N, K // BLOCK_SIZE, 1), device=weight.device, dtype=torch.float32)
    best_off = torch.zeros((N, K // BLOCK_SIZE, 1), device=weight.device, dtype=torch.float32)

    for ratio in torch.linspace(min_ratio, 1.0, grid_steps, device=weight.device):
        lo = torch.minimum(center - half * ratio, torch.zeros_like(center))
        hi = torch.maximum(center + half * ratio, torch.zeros_like(center))
        scale = (hi - lo) / 15.0
        inv_s = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
        zp_u = torch.clamp(torch.round(-lo * inv_s), 0.0, 15.0)
        offset = (8.0 - zp_u) * scale
        q = torch.where(
            scale > 0,
            torch.clamp(torch.round((wf - offset) * inv_s), -8.0, 7.0),
            torch.zeros_like(wf),
        )
        err = (wf - (q * scale + offset)).pow(2).sum(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_q = torch.where(better, q, best_q)
        best_s = torch.where(better, scale, best_s)
        best_off = torch.where(better, offset, best_off)

    deq = (best_q * best_s + best_off).reshape(N, K)
    return (
        best_q.to(torch.int8).reshape(N, K),
        best_s.squeeze(-1),
        best_off.squeeze(-1),
        deq,
    )


@torch.no_grad()
def gptq_quantize_qai4c32p(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    percdamp: float = 0.01,
    mse_clip: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Static-group (block-32) asymmetric GPTQ targeting KleidiAI qai4c32p (FP32 scale & offset).

    Returns:
        (q_int8 [N, K], scales_f32 [N, K // 32], offsets_f32 [N, K // 32], dequant_f32 [N, K])
    """
    W = weight.float().clone()
    N, K = W.shape
    if K % BLOCK_SIZE != 0:
        raise ValueError(f"in_channels={K} must be divisible by {BLOCK_SIZE}")
    H = hessian.float().clone()

    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    damp = percdamp * torch.mean(torch.diag(H))
    diag = torch.arange(K, device=W.device)
    H[diag, diag] += damp
    try:
        L = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(L)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)
    except RuntimeError:
        H[diag, diag] += damp * 10.0
        L = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(L)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)

    Q_int = torch.zeros((N, K), device=W.device, dtype=torch.int8)
    S_f32 = torch.zeros((N, K // BLOCK_SIZE), device=W.device, dtype=torch.float32)
    O_f32 = torch.zeros((N, K // BLOCK_SIZE), device=W.device, dtype=torch.float32)
    Q_deq = torch.zeros_like(W)

    for blk_idx, i1 in enumerate(range(0, K, BLOCK_SIZE)):
        i2 = i1 + BLOCK_SIZE
        W1 = W[:, i1:i2].clone()
        Q1_int = torch.zeros((N, BLOCK_SIZE), device=W.device, dtype=torch.int8)
        Q1_deq = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        if mse_clip:
            _, s_blk, off_blk, _ = quantize_block32_asym_mse_f32(
                W1, grid_steps=13, min_ratio=0.76
            )
            s_blk = s_blk.reshape(N)
            off_blk = off_blk.reshape(N)
        else:
            lo = torch.minimum(W1.amin(dim=-1), torch.zeros(N, device=W.device, dtype=W.dtype))
            hi = torch.maximum(W1.amax(dim=-1), torch.zeros(N, device=W.device, dtype=W.dtype))
            s_blk = (hi - lo) / 15.0
            inv_tmp = torch.where(s_blk > 0, 1.0 / s_blk, torch.zeros_like(s_blk))
            zp_u = torch.clamp(torch.round(-lo * inv_tmp), 0.0, 15.0)
            off_blk = (8.0 - zp_u) * s_blk

        S_f32[:, blk_idx] = s_blk
        O_f32[:, blk_idx] = off_blk
        inv_s = torch.where(s_blk > 0, 1.0 / s_blk, torch.zeros_like(s_blk))

        for i in range(BLOCK_SIZE):
            w_col = W1[:, i]
            d = Hinv1[i, i]
            q_i = torch.where(
                s_blk > 0,
                torch.clamp(torch.round((w_col - off_blk) * inv_s), -8.0, 7.0),
                torch.zeros_like(w_col),
            )
            q_val = q_i * s_blk + off_blk
            Q1_int[:, i] = q_i.to(torch.int8)
            Q1_deq[:, i] = q_val
            err = (w_col - q_val) / d
            W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err

        Q_int[:, i1:i2] = Q1_int
        Q_deq[:, i1:i2] = Q1_deq
        if i2 < K:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    return Q_int, S_f32, O_f32, Q_deq


@torch.no_grad()
def gptq_quantize_qsi4c32p(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    percdamp: float = 0.01,
    mse_clip: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Static-group (block-32) GPTQ targeting KleidiAI qsi4c32p BF16 scale grid.

    Preserves contiguous K-channel order (no runtime permutation overhead).

    Returns:
        (q_int8 [N, K], scales_u16 [N, K // 32], dequant_f32 [N, K])
    """
    W = weight.float().clone()
    N, K = W.shape
    if K % BLOCK_SIZE != 0:
        raise ValueError(f"in_channels={K} must be divisible by {BLOCK_SIZE}")
    H = hessian.float().clone()

    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    damp = percdamp * torch.mean(torch.diag(H))
    diag = torch.arange(K, device=W.device)
    H[diag, diag] += damp
    try:
        L = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(L)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)
    except RuntimeError:
        H[diag, diag] += damp * 10.0
        L = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(L)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)

    Q_int = torch.zeros((N, K), device=W.device, dtype=torch.int8)
    S_u16 = torch.zeros((N, K // BLOCK_SIZE), device=W.device, dtype=torch.uint16)
    Q_deq = torch.zeros_like(W)

    for blk_idx, i1 in enumerate(range(0, K, BLOCK_SIZE)):
        i2 = i1 + BLOCK_SIZE
        W1 = W[:, i1:i2].clone()
        Q1_int = torch.zeros((N, BLOCK_SIZE), device=W.device, dtype=torch.int8)
        Q1_deq = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        if mse_clip:
            _, s_blk_u16, _ = quantize_block32_mse_rne(W1, grid_steps=13, min_ratio=0.76)
            s_blk_u16 = s_blk_u16.reshape(N)
        else:
            idx = W1.abs().argmax(dim=-1, keepdim=True)
            s_raw = (W1.gather(-1, idx) / -8.0).reshape(N)
            s_blk_u16 = fp32_to_bf16_bits_rne(s_raw)

        S_u16[:, blk_idx] = s_blk_u16
        s_blk_f32 = bf16_bits_to_fp32(s_blk_u16)
        inv_s = torch.where(s_blk_f32 != 0, 1.0 / s_blk_f32, torch.zeros_like(s_blk_f32))

        for i in range(BLOCK_SIZE):
            w_col = W1[:, i]
            d = Hinv1[i, i]
            q_i = torch.clamp(torch.round(w_col * inv_s), -8.0, 7.0)
            q_val = q_i * s_blk_f32
            Q1_int[:, i] = q_i.to(torch.int8)
            Q1_deq[:, i] = q_val
            err = (w_col - q_val) / d
            W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err

        Q_int[:, i1:i2] = Q1_int
        Q_deq[:, i1:i2] = Q1_deq
        if i2 < K:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    return Q_int, S_u16, Q_deq


@torch.no_grad()
def apply_awq_scaling(
    model: nn.Module,
    calib_batches: List[torch.Tensor],
    max_calib_batches: int = 32,
) -> None:
    """Offline AWQ per-channel scaling folded into RMSNorms (0% runtime overhead)."""
    dev = next(model.parameters()).device
    act_abs_mean: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}

    def make_hook(name: str):
        def hook(_mod, inp, _out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            m = x.abs().mean(dim=0)
            if name not in act_abs_mean:
                act_abs_mean[name] = m
                counts[name] = 1
            else:
                act_abs_mean[name] += m
                counts[name] += 1

        return hook

    hooks = []
    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.q_proj.register_forward_hook(make_hook(f"l{i}.qkv")))
        hooks.append(layer.mlp.gate_proj.register_forward_hook(make_hook(f"l{i}.gu")))
    for batch in calib_batches[:max_calib_batches]:
        model(batch.to(dev), use_cache=False)
    for h in hooks:
        h.remove()
    for k in act_abs_mean:
        act_abs_mean[k] /= counts[k]

    def search_best_scale(linears: List[nn.Linear], x_mean: torch.Tensor) -> torch.Tensor:
        w_cat = torch.cat([lin.weight.data.float() for lin in linears], dim=0)
        w_mean = w_cat.abs().mean(dim=0).clamp(min=1e-6)
        x_m = x_mean.clamp(min=1e-6)
        best_err = float("inf")
        best_s = torch.ones_like(x_m)
        for alpha in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8):
            s = x_m.pow(alpha) / w_mean.pow(1.0 - alpha)
            s = s / (s.max() * s.min()).sqrt().clamp(min=1e-6)
            s = s.clamp(0.1, 10.0)
            _, _, w_q = quantize_block32_mse_rne(
                w_cat * s.unsqueeze(0), grid_steps=7, min_ratio=0.80
            )
            err = ((w_q / s.unsqueeze(0) - w_cat) * x_m.unsqueeze(0)).pow(2).mean().item()
            if err < best_err:
                best_err = err
                best_s = s
        return best_s

    for i, layer in enumerate(model.model.layers):
        s_qkv = search_best_scale(
            [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj],
            act_abs_mean[f"l{i}.qkv"],
        )
        layer.input_layernorm.weight.data.copy_(
            (layer.input_layernorm.weight.data.float() / s_qkv).to(
                layer.input_layernorm.weight.dtype
            )
        )
        for proj in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
        ):
            proj.weight.data.copy_(
                (proj.weight.data.float() * s_qkv.unsqueeze(0)).to(proj.weight.dtype)
            )

        s_gu = search_best_scale(
            [layer.mlp.gate_proj, layer.mlp.up_proj], act_abs_mean[f"l{i}.gu"]
        )
        layer.post_attention_layernorm.weight.data.copy_(
            (layer.post_attention_layernorm.weight.data.float() / s_gu).to(
                layer.post_attention_layernorm.weight.dtype
            )
        )
        for proj in (layer.mlp.gate_proj, layer.mlp.up_proj):
            proj.weight.data.copy_(
                (proj.weight.data.float() * s_gu.unsqueeze(0)).to(proj.weight.dtype)
            )


@torch.no_grad()
def calibrate_and_quantize_kai_w4a32(
    model: nn.Module,
    calib_batches: List[torch.Tensor],
    method: str = "quarot_gptq",
    quantize_lm_head: bool = True,
    quarot_seed: int = 42,
    use_r2: bool = True,
    percdamp: float = 0.01,
    asymmetric: bool = False,
    verbose: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    """Run offline rotation/scaling + sequential layer-wise GPTQ for KAI W4A32.

    Args:
        model: Hugging Face CausalLM on target device (CPU or CUDA).
        calib_batches: Calibration token ID tensors [1, seq_len].
        method: One of {"quarot_gptq", "awq_gptq", "gptq"}.
        quantize_lm_head: Whether to also GPTQ-quantize lm_head.weight.
        quarot_seed: Deterministic seed for Hadamard R1/R2 signs.
        use_r2: Whether to apply per-KV-head R2 between v_proj and o_proj.
        percdamp: GPTQ Hessian diagonal damping ratio.
        verbose: Print per-layer progress.

    Returns:
        (fp_params, prequant_params):
            - fp_params: transformed FP32 state_dict entries for non-quantized params
              (embed_tokens, RMSNorms, q_norm/k_norm, etc.) plus untied lm_head if not quantized.
            - prequant_params: mapping from weight key (e.g. "model.layers.0.self_attn.q_proj.weight"
              and "lm_head.weight") to PreQuantizedKaiTensor(qweight, bf16_scales, bias).
    """
    if method not in ("quarot_gptq", "awq_gptq", "gptq"):
        raise ValueError(f"Unsupported KAI W4A32 calibration method: {method!r}")
    if not calib_batches:
        raise ValueError("calib_batches must be non-empty for GPTQ calibration")

    dev = next(model.parameters()).device
    model.eval()

    # Step 1: Optional offline equivalence transform (0% runtime overhead)
    if method == "quarot_gptq":
        if verbose:
            print(f"[mllm-quant] Applying offline QuaRot (R1 + R2={use_r2}, seed={quarot_seed})...")
        apply_quarot_r1_r2(model, use_r2=use_r2, seed=quarot_seed, device=dev)
    elif method == "awq_gptq":
        if verbose:
            print("[mllm-quant] Applying offline AWQ per-channel scaling...")
        apply_awq_scaling(model, calib_batches)

    # Ensure lm_head is untied when quantizing it separately from FP32 embed_tokens
    if (
        quantize_lm_head
        and model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    ):
        model.lm_head.weight = nn.Parameter(
            model.model.embed_tokens.weight.detach().clone()
        )

    # Step 2: Capture inputs to decoder layer 0
    layer_inputs: List[torch.Tensor] = []
    pos_emb_ref: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None]

    def catch_first(_mod, args, kwargs):
        layer_inputs.append(args[0].detach().cpu())
        if pos_emb_ref[0] is None and "position_embeddings" in kwargs:
            pe = kwargs["position_embeddings"]
            pos_emb_ref[0] = (pe[0].detach().cpu(), pe[1].detach().cpu())
        raise ValueError("STOP")

    handle = model.model.layers[0].register_forward_pre_hook(catch_first, with_kwargs=True)
    for batch in calib_batches:
        try:
            model(batch.to(dev), use_cache=False)
        except ValueError:
            pass
    handle.remove()

    seq_len = calib_batches[0].shape[1]
    causal_mask = torch.full(
        (1, 1, seq_len, seq_len), float("-inf"), device=dev, dtype=torch.float32
    )
    causal_mask = torch.triu(causal_mask, diagonal=1)
    pe = (
        (pos_emb_ref[0][0].to(dev), pos_emb_ref[0][1].to(dev))
        if pos_emb_ref[0] is not None
        else None
    )

    prequant: Dict[str, object] = {}

    # Step 3: Sequential layer-by-layer GPTQ with propagated quantized activations
    for layer_idx, layer in enumerate(model.model.layers):
        prefix = f"model.layers.{layer_idx}"
        named_linears = {
            f"{prefix}.self_attn.q_proj": layer.self_attn.q_proj,
            f"{prefix}.self_attn.k_proj": layer.self_attn.k_proj,
            f"{prefix}.self_attn.v_proj": layer.self_attn.v_proj,
            f"{prefix}.self_attn.o_proj": layer.self_attn.o_proj,
            f"{prefix}.mlp.gate_proj": layer.mlp.gate_proj,
            f"{prefix}.mlp.up_proj": layer.mlp.up_proj,
            f"{prefix}.mlp.down_proj": layer.mlp.down_proj,
        }
        hessians: Dict[str, torch.Tensor] = {}
        nsamples: Dict[str, int] = {}

        def make_h_hook(name: str):
            def hook(_mod, inp, _out):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                h_cur = x.T @ x
                if name not in hessians:
                    hessians[name] = h_cur
                    nsamples[name] = x.shape[0]
                else:
                    hessians[name] += h_cur
                    nsamples[name] += x.shape[0]

            return hook

        hooks = [mod.register_forward_hook(make_h_hook(n)) for n, mod in named_linears.items()]
        for inp_cpu in layer_inputs:
            kwargs = {"attention_mask": causal_mask, "use_cache": False}
            if pe is not None:
                kwargs["position_embeddings"] = pe
            layer(inp_cpu.to(dev), **kwargs)
        for h in hooks:
            h.remove()

        for mod_name, mod in named_linears.items():
            H = 2.0 * hessians[mod_name] / max(nsamples[mod_name], 1)
            bias_np = (
                mod.bias.detach().float().cpu().numpy().copy()
                if mod.bias is not None
                else None
            )
            if asymmetric:
                q_int, s_f32, off_f32, deq = gptq_quantize_qai4c32p(
                    mod.weight.data, H, percdamp=percdamp, mse_clip=True
                )
                mod.weight.data.copy_(deq.to(mod.weight.dtype))
                prequant[f"{mod_name}.weight"] = PreQuantizedKaiAsymTensor(
                    qweight=q_int.cpu().numpy().copy(),
                    scales=s_f32.cpu().numpy().copy(),
                    offsets=off_f32.cpu().numpy().copy(),
                    bias=bias_np,
                )
            else:
                q_int, s_u16, deq = gptq_quantize_qsi4c32p(
                    mod.weight.data, H, percdamp=percdamp, mse_clip=True
                )
                mod.weight.data.copy_(deq.to(mod.weight.dtype))
                prequant[f"{mod_name}.weight"] = PreQuantizedKaiTensor(
                    qweight=q_int.cpu().numpy().copy(),
                    bf16_scales=s_u16.cpu().numpy().copy(),
                    bias=bias_np,
                )
        del hessians

        next_inputs: List[torch.Tensor] = []
        for inp_cpu in layer_inputs:
            kwargs = {"attention_mask": causal_mask, "use_cache": False}
            if pe is not None:
                kwargs["position_embeddings"] = pe
            out = layer(inp_cpu.to(dev), **kwargs)
            out_t = out[0] if isinstance(out, tuple) else out
            next_inputs.append(out_t.detach().cpu())
        layer_inputs = next_inputs
        if verbose and ((layer_idx + 1) % 7 == 0 or layer_idx + 1 == len(model.model.layers)):
            print(f"[mllm-quant] GPTQ layer {layer_idx + 1}/{len(model.model.layers)} done")

    if quantize_lm_head:
        hidden = int(model.config.hidden_size)
        H_lm = torch.zeros((hidden, hidden), device=dev, dtype=torch.float32)
        n_lm = 0
        for inp_cpu in layer_inputs:
            x = model.model.norm(inp_cpu.to(dev)).float().reshape(-1, hidden)
            H_lm += x.T @ x
            n_lm += x.shape[0]
        H_lm = 2.0 * H_lm / max(n_lm, 1)
        bias_np = (
            model.lm_head.bias.detach().float().cpu().numpy().copy()
            if model.lm_head.bias is not None
            else None
        )
        if asymmetric:
            q_lm, s_lm, off_lm, deq_lm = gptq_quantize_qai4c32p(
                model.lm_head.weight.data, H_lm, percdamp=percdamp, mse_clip=True
            )
            model.lm_head.weight.data.copy_(deq_lm.to(model.lm_head.weight.dtype))
            prequant["lm_head.weight"] = PreQuantizedKaiAsymTensor(
                qweight=q_lm.cpu().numpy().copy(),
                scales=s_lm.cpu().numpy().copy(),
                offsets=off_lm.cpu().numpy().copy(),
                bias=bias_np,
            )
        else:
            q_lm, s_lm, deq_lm = gptq_quantize_qsi4c32p(
                model.lm_head.weight.data, H_lm, percdamp=percdamp, mse_clip=True
            )
            model.lm_head.weight.data.copy_(deq_lm.to(model.lm_head.weight.dtype))
            prequant["lm_head.weight"] = PreQuantizedKaiTensor(
                qweight=q_lm.cpu().numpy().copy(),
                bf16_scales=s_lm.cpu().numpy().copy(),
                bias=bias_np,
            )
        if verbose:
            print("[mllm-quant] GPTQ lm_head done")

    # Collect remaining non-quantized FP32 parameters
    quantized_keys = set(prequant.keys())
    for k, pq in prequant.items():
        if pq.bias is not None:
            quantized_keys.add(k[:-7] + ".bias")

    fp_params: Dict[str, torch.Tensor] = {}
    for name, param in model.state_dict().items():
        if name not in quantized_keys:
            fp_params[name] = param.detach().float().cpu().contiguous()

    return fp_params, prequant
