"""Reference RMSNorm + SwiGLU + GQA Transformer and its weightshift adapter."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from weightshift.adapters.base import TransformerAdapter
from weightshift.config import TargetConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (rotationally invariant when weight == 1)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


@dataclass(frozen=True)
class MinimalGPTConfig:
    vocab_size: int = 256
    d_model: int = 128
    n_heads: int = 8
    n_kv_heads: int = 4
    intermediate_size: int = 256
    num_layers: int = 4
    max_seq_len: int = 128
    norm_eps: float = 1e-6


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: MinimalGPTConfig) -> None:
        super().__init__()
        assert config.d_model % config.n_heads == 0
        assert config.n_heads % config.n_kv_heads == 0
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.d_model // config.n_heads
        self.n_rep = config.n_heads // config.n_kv_heads

        self.q_proj = nn.Linear(config.d_model, config.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_heads * self.head_dim, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        return self.o_proj(out)


class SwiGLUMLP(nn.Module):
    def __init__(self, config: MinimalGPTConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: MinimalGPTConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.mlp_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.mlp(self.mlp_norm(x))
        return x


class MinimalGPT(nn.Module):
    """Self-contained causal Transformer with RMSNorm, GQA, and SwiGLU."""

    def __init__(self, config: MinimalGPTConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_layers)]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.final_norm(x))


class MinimalGPTAdapter(TransformerAdapter):
    """Adapter wiring MinimalGPT into the weightshift compression pipeline."""

    model: MinimalGPT

    @property
    def d_model(self) -> int:
        return self.model.config.d_model

    @property
    def n_heads(self) -> int:
        return self.model.config.n_heads

    @property
    def n_kv_heads(self) -> int:
        return self.model.config.n_kv_heads

    @property
    def head_dim(self) -> int:
        return self.model.config.d_model // self.model.config.n_heads

    @property
    def intermediate_size(self) -> int:
        return self.model.config.intermediate_size

    @property
    def num_layers(self) -> int:
        return self.model.config.num_layers

    @property
    def vocab_size(self) -> int:
        return self.model.config.vocab_size

    @property
    def max_seq_len(self) -> int:
        return self.model.config.max_seq_len

    def get_embed_tokens(self) -> nn.Embedding:
        return self.model.embed_tokens

    def get_final_norm(self) -> nn.Module:
        return self.model.final_norm

    def get_lm_head(self) -> nn.Linear:
        return self.model.lm_head

    def get_layer(self, idx: int) -> nn.Module:
        return self.model.layers[idx]

    def get_attn_norm(self, idx: int) -> nn.Module:
        return self.model.layers[idx].attn_norm

    def get_mlp_norm(self, idx: int) -> nn.Module:
        return self.model.layers[idx].mlp_norm

    def get_q_proj(self, idx: int) -> nn.Linear:
        return self.model.layers[idx].attn.q_proj

    def get_k_proj(self, idx: int) -> nn.Linear:
        return self.model.layers[idx].attn.k_proj

    def get_v_proj(self, idx: int) -> nn.Linear:
        return self.model.layers[idx].attn.v_proj

    def get_attn_out(self, idx: int) -> nn.Linear:
        return self.model.layers[idx].attn.o_proj

    def get_mlp_gate(self, idx: int) -> nn.Linear:
        return self.model.layers[idx].mlp.gate_proj

    def get_mlp_up(self, idx: int) -> nn.Linear:
        return self.model.layers[idx].mlp.up_proj

    def get_mlp_down(self, idx: int) -> nn.Linear:
        return self.model.layers[idx].mlp.down_proj

    def build_empty_student(self, target_config: TargetConfig) -> MinimalGPTAdapter:
        student_cfg = MinimalGPTConfig(
            vocab_size=self.vocab_size,
            d_model=target_config.d_model,
            n_heads=target_config.n_heads,
            n_kv_heads=target_config.n_kv_heads,
            intermediate_size=target_config.intermediate_size,
            num_layers=target_config.num_layers,
            max_seq_len=self.max_seq_len,
            norm_eps=self.model.config.norm_eps,
        )
        return MinimalGPTAdapter(MinimalGPT(student_cfg))
