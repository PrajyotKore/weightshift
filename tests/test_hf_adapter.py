"""Tests for HFCausalLMAdapter with Qwen2-style biases and tied word embeddings."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from weightshift import TargetConfig, compress_init, verify_rotation_equivalence
from weightshift.adapters import HFCausalLMAdapter, RMSNorm


@dataclass
class MockHFConfig:
    vocab_size: int = 48
    hidden_size: int = 64
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    intermediate_size: int = 128
    num_hidden_layers: int = 3
    head_dim: int = 8
    max_position_embeddings: int = 32
    tie_word_embeddings: bool = True


class MockHFAttention(nn.Module):
    def __init__(self, cfg: MockHFConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.num_heads // self.num_kv_heads

        # Biases enabled on q/k/v to mirror Qwen2ForCausalLM.
        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, -1))


class MockHFMLP(nn.Module):
    def __init__(self, cfg: MockHFConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MockHFLayer(nn.Module):
    def __init__(self, cfg: MockHFConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size)
        self.self_attn = MockHFAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size)
        self.mlp = MockHFMLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class MockHFBackbone(nn.Module):
    def __init__(self, cfg: MockHFConfig) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([MockHFLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class MockHFCausalLM(nn.Module):
    def __init__(self, cfg: MockHFConfig) -> None:
        super().__init__()
        self.config = cfg
        self.model = MockHFBackbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.model(input_ids))


def _make_mock_hf_teacher() -> HFCausalLMAdapter:
    torch.manual_seed(11)
    model = MockHFCausalLM(MockHFConfig())
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_(0.6 + torch.rand_like(param))
            elif "bias" in name:
                param.copy_(0.1 * torch.randn_like(param))
    return HFCausalLMAdapter(model)


def test_hf_adapter_rotation_equivalence_with_biases_and_tied_embeddings() -> None:
    teacher = _make_mock_hf_teacher()
    assert teacher.get_embed_tokens().weight.data_ptr() == teacher.get_lm_head().weight.data_ptr()

    x = torch.randint(0, teacher.vocab_size, (3, 12))
    max_diff = verify_rotation_equivalence(teacher, x, atol=1e-4)
    assert max_diff < 1e-4


def test_hf_adapter_compress_init_unties_and_preserves_gradients() -> None:
    teacher = _make_mock_hf_teacher()
    calib = [torch.randint(0, teacher.vocab_size, (4, 12)) for _ in range(3)]
    target = TargetConfig(
        d_model=32, n_heads=4, n_kv_heads=1, intermediate_size=64, num_layers=2
    )
    student, report = compress_init(teacher, target, calib)

    assert student.model.config.tie_word_embeddings is False
    assert student.get_embed_tokens().weight.data_ptr() != student.get_lm_head().weight.data_ptr()
    assert report.student_params < report.teacher_params
    assert student.get_q_proj(0).bias.shape == (4 * 8,)
    assert student.get_k_proj(0).bias.shape == (1 * 8,)

    x = torch.randint(0, teacher.vocab_size, (2, 10))
    logits = student.model(x)
    assert logits.shape == (2, 10, teacher.vocab_size)
    logits.pow(2).mean().backward()
    for p in student.model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
