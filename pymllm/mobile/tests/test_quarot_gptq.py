# Copyright (c) MLLM Team.
# Licensed under the MIT License.
"""Unit tests for offline QuaRot (R1+R2), BF16 RNE encoding, and static-group GPTQ."""

import unittest

import torch
import torch.nn as nn

from pymllm.mobile.quantize.gptq import (
    bf16_bits_to_fp32,
    fp32_to_bf16_bits_rne,
    gptq_quantize_qai4c32p,
    gptq_quantize_qsi4c32p,
    quantize_block32_asym_mse_f32,
    quantize_block32_mse_rne,
)
from pymllm.mobile.quantize.spinquant import (
    apply_quarot_r1_r2,
    random_orthogonal_hadamard,
    sylvester_hadamard,
)


class _DummyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.5, 2.5, dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class _DummyAttn(nn.Module):
    def __init__(self, hidden: int, n_q: int, n_kv: int, head_dim: int):
        super().__init__()
        self.n_q = n_q
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden, n_q * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_q * head_dim, hidden, bias=False)
        self.q_norm = _DummyRMSNorm(head_dim)
        self.k_norm = _DummyRMSNorm(head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, S, self.n_q, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, S, self.n_kv, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.n_kv, self.head_dim).transpose(1, 2)
        rep = self.n_q // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, v).transpose(1, 2).reshape(B, S, self.n_q * self.head_dim)
        return self.o_proj(out)


class _DummyMLP(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _DummyLayer(nn.Module):
    def __init__(self, hidden: int, inter: int, n_q: int, n_kv: int, head_dim: int):
        super().__init__()
        self.input_layernorm = _DummyRMSNorm(hidden)
        self.self_attn = _DummyAttn(hidden, n_q, n_kv, head_dim)
        self.post_attention_layernorm = _DummyRMSNorm(hidden)
        self.mlp = _DummyMLP(hidden, inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _DummyConfig:
    hidden_size = 64
    head_dim = 16
    num_attention_heads = 4
    num_key_value_heads = 2


class _DummyCausalLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = _DummyConfig()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(32, 64)
        self.model.layers = nn.ModuleList([_DummyLayer(64, 96, 4, 2, 16) for _ in range(2)])
        self.model.norm = _DummyRMSNorm(64)
        self.lm_head = nn.Linear(64, 32, bias=False)
        # Tied embeddings like Qwen3
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.model.embed_tokens(ids)
        for layer in self.model.layers:
            x = layer(x)
        return self.lm_head(self.model.norm(x))


class QuaRotGPTQTest(unittest.TestCase):
    def test_hadamard_orthogonality_power_of_two_and_non_power_of_two(self):
        for dim in (32, 64, 96):
            R = random_orthogonal_hadamard(dim, seed=7)
            eye = torch.eye(dim, dtype=torch.float64)
            self.assertLess((R.T @ R - eye).abs().max().item(), 1e-12)
            H = sylvester_hadamard(dim, device=torch.device("cpu"))
            self.assertLess((H.T @ H - eye).abs().max().item(), 1e-12)

    def test_bf16_rne_roundtrip_and_bounds(self):
        torch.manual_seed(0)
        w = torch.randn(16, 64)
        q, s_u16, deq = quantize_block32_mse_rne(w)
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(s_u16.dtype, torch.uint16)
        self.assertGreaterEqual(int(q.min().item()), -8)
        self.assertLessEqual(int(q.max().item()), 7)
        s_f32 = bf16_bits_to_fp32(s_u16)
        recon = (q.float().reshape(16, 2, 32) * s_f32.unsqueeze(-1)).reshape(16, 64)
        self.assertLess((recon - deq).abs().max().item(), 1e-7)
        bits = fp32_to_bf16_bits_rne(torch.tensor([1.0, -0.5]))
        self.assertTrue(torch.allclose(bf16_bits_to_fp32(bits), torch.tensor([1.0, -0.5])))

    def test_quarot_r1_r2_fp32_invariance_on_tied_gqa_model(self):
        torch.manual_seed(123)
        model = _DummyCausalLM().eval()
        ids = torch.tensor([[1, 5, 9, 12, 3]])
        with torch.no_grad():
            ref = model(ids)
        apply_quarot_r1_r2(model, use_r2=True, seed=42)
        with torch.no_grad():
            rot = model(ids)
        self.assertLess((ref - rot).abs().max().item(), 5e-5)
        self.assertNotEqual(
            model.lm_head.weight.data_ptr(), model.model.embed_tokens.weight.data_ptr()
        )

    def test_gptq_beats_rtn_on_correlated_inputs(self):
        torch.manual_seed(42)
        N, K = 32, 64
        # Correlated input features with strong outlier channels
        base = torch.randn(256, 8)
        proj = torch.randn(8, K)
        X = base @ proj + 0.05 * torch.randn(256, K)
        X[:, 0] *= 15.0
        X[:, 17] *= 12.0
        W = torch.randn(N, K) * 0.2
        Y_ref = X @ W.T

        # Baseline RTN
        _, _, W_rtn = quantize_block32_mse_rne(W, grid_steps=1, min_ratio=1.0)
        err_rtn = (Y_ref - X @ W_rtn.T).pow(2).mean().item()

        # Static-group GPTQ
        H = 2.0 * (X.T @ X) / X.shape[0]
        q_int, s_u16, W_gptq = gptq_quantize_qsi4c32p(W, H, percdamp=0.01, mse_clip=True)
        err_gptq = (Y_ref - X @ W_gptq.T).pow(2).mean().item()

        self.assertGreaterEqual(int(q_int.min().item()), -8)
        self.assertLessEqual(int(q_int.max().item()), 7)
        self.assertLess(err_gptq, err_rtn * 0.6)

    def test_asymmetric_qai4c32p_gptq_beats_symmetric_on_skewed_weights(self):
        torch.manual_seed(99)
        N, K = 32, 64
        X = torch.randn(256, K)
        # Skewed non-zero-mean weights where asymmetric offset provides extra precision
        W = torch.randn(N, K) * 0.15 + 0.35
        Y_ref = X @ W.T

        q_mse, s_mse, o_mse, deq_mse = quantize_block32_asym_mse_f32(W)
        self.assertEqual(q_mse.dtype, torch.int8)
        self.assertGreaterEqual(int(q_mse.min().item()), -8)
        self.assertLessEqual(int(q_mse.max().item()), 7)
        recon = (
            q_mse.float().reshape(N, 2, 32) * s_mse.unsqueeze(-1) + o_mse.unsqueeze(-1)
        ).reshape(N, K)
        self.assertLess((recon - deq_mse).abs().max().item(), 1e-6)

        # Verify integer zero-point contract: offset / scale is an exact integer in [-7, 8]
        # so 0.0 lands on an exact quantization bin whenever 0 lies in the block range.
        ratio_zp = o_mse / s_mse.clamp(min=1e-12)
        self.assertLess((ratio_zp - torch.round(ratio_zp)).abs().max().item(), 1e-5)

        H = 2.0 * (X.T @ X) / X.shape[0]
        _, _, W_sym = gptq_quantize_qsi4c32p(W, H, percdamp=0.01, mse_clip=True)
        q_asym, s_asym, o_asym, W_asym = gptq_quantize_qai4c32p(
            W, H, percdamp=0.01, mse_clip=True
        )
        self.assertGreaterEqual(int(q_asym.min().item()), -8)
        self.assertLessEqual(int(q_asym.max().item()), 7)
        err_sym = (Y_ref - X @ W_sym.T).pow(2).mean().item()
        err_asym = (Y_ref - X @ W_asym.T).pow(2).mean().item()
        self.assertLess(err_asym, err_sym * 0.5)


if __name__ == "__main__":
    unittest.main()
