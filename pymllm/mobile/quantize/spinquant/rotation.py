# Copyright (c) MLLM Team.
# Licensed under the MIT License.
"""Offline QuaRot / SpinQuant orthogonal rotations (R1 + R2) for mobile ARM CPU.

All transformations implemented here are strictly absorbed offline into FP32
model weights and RMSNorm scales before quantization packing, introducing 0%
runtime overhead on ARM CPU runners (Qwen3, Llama, MiniCPM, Qwen2, etc.).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


def sylvester_hadamard(
    n: int, device: torch.device, dtype: torch.dtype = torch.float64
) -> torch.Tensor:
    """Constructs a normalized n x n Sylvester Walsh-Hadamard matrix (H^T H = I).

    For power-of-2 n, returns the full orthogonal Hadamard matrix. For non-power-of-2
    even multiples (e.g. hidden_size = 1536 = 3 * 512), constructs a block-diagonal
    orthogonal matrix from the largest power-of-2 divisor, preserving exact orthogonality.
    """
    if n <= 0:
        raise ValueError(f"Hadamard dimension must be positive, got {n}")
    # Largest power of 2 dividing n
    pow2 = n & -n
    H = torch.tensor([[1.0]], device=device, dtype=dtype)
    while H.shape[0] < pow2:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H / math.sqrt(pow2)
    if pow2 == n:
        return H
    blocks = n // pow2
    return torch.block_diag(*([H] * blocks))


def random_orthogonal_hadamard(
    n: int, seed: int = 42, device: Optional[torch.device] = None
) -> torch.Tensor:
    """Deterministic randomized orthogonal Hadamard matrix R = H @ diag(s), R^T R = I."""
    dev = device or torch.device("cpu")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(0, 2, (n,), generator=gen) * 2 - 1).to(
        device=dev, dtype=torch.float64
    )
    H = sylvester_hadamard(n, device=dev, dtype=torch.float64)
    return H * signs.unsqueeze(0)


def _get_head_dim(cfg) -> int:
    if getattr(cfg, "head_dim", None) is not None:
        return int(cfg.head_dim)
    return int(cfg.hidden_size) // int(cfg.num_attention_heads)


@torch.no_grad()
def apply_quarot_r1_r2(
    model: nn.Module,
    use_r2: bool = True,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> None:
    """Apply exact offline QuaRot (R1 residual + R2 V/O head) rotation to a HF CausalLM.

    Supports Llama-family / Qwen2 / Qwen3 / MiniCPM decoder layouts exposing:
      - model.embed_tokens
      - model.layers[i].{input_layernorm, post_attention_layernorm}
      - model.layers[i].self_attn.{q_proj, k_proj, v_proj, o_proj}
      - model.layers[i].mlp.{gate_proj, up_proj, down_proj}
      - model.norm and lm_head

    Because mllm stores `lm_head_out.weight` separately from FP32 `embed_tokens.weight`,
    any tied `lm_head` parameter is explicitly untied before folding `model.norm` into it.
    """
    cfg = model.config
    hidden = int(cfg.hidden_size)
    head_dim = _get_head_dim(cfg)
    n_q = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_q))

    # Infer computation device from model parameters if omitted
    dev = device or next(model.parameters()).device
    R1 = random_orthogonal_hadamard(hidden, seed=seed, device=dev)

    # Untie lm_head so final_norm can fold cleanly into lm_head without altering embed_tokens
    if model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr():
        model.lm_head.weight = nn.Parameter(
            model.model.embed_tokens.weight.detach().clone()
        )

    # 1. Embed: E' = E @ R1
    emb = model.model.embed_tokens.weight
    emb.data.copy_((emb.data.to(dev, dtype=torch.float64) @ R1).to(emb.dtype))

    # 2. Decoder layers
    for layer_idx, layer in enumerate(model.model.layers):
        # Fold input_layernorm into q/k/v_proj and rotate input by R1
        g_in = layer.input_layernorm.weight.data.to(dev, dtype=torch.float64)
        for proj in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
        ):
            W = proj.weight.data.to(dev, dtype=torch.float64)
            proj.weight.data.copy_(((W * g_in.unsqueeze(0)) @ R1).to(proj.weight.dtype))
        layer.input_layernorm.weight.data.fill_(1.0)

        # Rotate o_proj output back to rotated residual space: W_o' = R1^T @ W_o
        Wo = R1.T @ layer.self_attn.o_proj.weight.data.to(dev, dtype=torch.float64)
        if layer.self_attn.o_proj.bias is not None:
            bo = layer.self_attn.o_proj.bias.data.to(dev, dtype=torch.float64)
            layer.self_attn.o_proj.bias.data.copy_(
                (R1.T @ bo).to(layer.self_attn.o_proj.bias.dtype)
            )

        # Optional per-head R2 between v_proj and o_proj (safe under GQA when shared across heads)
        if use_r2:
            R2 = random_orthogonal_hadamard(
                head_dim, seed=seed + 1000 + layer_idx, device=dev
            )
            Wv = layer.self_attn.v_proj.weight.data.to(dev, dtype=torch.float64)
            Wv = torch.einsum("ij,hjk->hik", R2.T, Wv.view(n_kv, head_dim, hidden))
            layer.self_attn.v_proj.weight.data.copy_(
                Wv.reshape(n_kv * head_dim, hidden).to(layer.self_attn.v_proj.weight.dtype)
            )
            if layer.self_attn.v_proj.bias is not None:
                bv = layer.self_attn.v_proj.bias.data.to(dev, dtype=torch.float64).view(
                    n_kv, head_dim
                )
                layer.self_attn.v_proj.bias.data.copy_(
                    torch.einsum("ij,hj->hi", R2.T, bv)
                    .reshape(n_kv * head_dim)
                    .to(layer.self_attn.v_proj.bias.dtype)
                )
            Wo = torch.einsum("ohj,jk->ohk", Wo.view(hidden, n_q, head_dim), R2).reshape(
                hidden, n_q * head_dim
            )

        layer.self_attn.o_proj.weight.data.copy_(Wo.to(layer.self_attn.o_proj.weight.dtype))

        # Fold post_attention_layernorm into gate_proj, up_proj and rotate input by R1
        g_post = layer.post_attention_layernorm.weight.data.to(dev, dtype=torch.float64)
        for proj in (layer.mlp.gate_proj, layer.mlp.up_proj):
            W = proj.weight.data.to(dev, dtype=torch.float64)
            proj.weight.data.copy_(((W * g_post.unsqueeze(0)) @ R1).to(proj.weight.dtype))
        layer.post_attention_layernorm.weight.data.fill_(1.0)

        # Rotate down_proj output into rotated residual space: W_down' = R1^T @ W_down
        Wd = R1.T @ layer.mlp.down_proj.weight.data.to(dev, dtype=torch.float64)
        layer.mlp.down_proj.weight.data.copy_(Wd.to(layer.mlp.down_proj.weight.dtype))
        if layer.mlp.down_proj.bias is not None:
            bd = layer.mlp.down_proj.bias.data.to(dev, dtype=torch.float64)
            layer.mlp.down_proj.bias.data.copy_(
                (R1.T @ bd).to(layer.mlp.down_proj.bias.dtype)
            )

    # 3. Fold final norm into lm_head and rotate by R1
    g_final = model.model.norm.weight.data.to(dev, dtype=torch.float64)
    W_lm = model.lm_head.weight.data.to(dev, dtype=torch.float64)
    model.lm_head.weight.data.copy_(
        ((W_lm * g_final.unsqueeze(0)) @ R1).to(model.lm_head.weight.dtype)
    )
    model.model.norm.weight.data.fill_(1.0)
