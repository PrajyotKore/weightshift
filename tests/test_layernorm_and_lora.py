"""Unit tests for v0.3.0 additions: LayerNorm folding and LoRA config guards."""

import pytest
import torch
import torch.nn as nn

from weightshift import (
    CenteredRMSNorm,
    DistillationConfig,
    fold_layernorm_into_linears,
)


def test_layernorm_fold_is_mathematically_exact() -> None:
    torch.manual_seed(0)
    d_in, d_out = 32, 48
    ln = nn.LayerNorm(d_in, eps=1e-5)
    lin1 = nn.Linear(d_in, d_out, bias=True)
    lin2 = nn.Linear(d_in, d_out, bias=False)

    # Non-trivial affine params.
    with torch.no_grad():
        ln.weight.copy_(0.5 + torch.rand(d_in))
        ln.bias.copy_(0.2 * torch.randn(d_in))

    x = torch.randn(4, 10, d_in)
    h = ln(x)
    y1_orig = lin1(h)
    y2_orig = lin2(h)

    centered_norm = fold_layernorm_into_linears(ln, [lin1, lin2])
    assert isinstance(centered_norm, CenteredRMSNorm)

    h_new = centered_norm(x)
    y1_new = lin1(h_new)
    y2_new = lin2(h_new)

    assert (y1_orig - y1_new).abs().max().item() < 1e-5
    assert (y2_orig - y2_new).abs().max().item() < 1e-5


def test_lora_config_validation() -> None:
    cfg = DistillationConfig(use_lora=True, lora_r=8, lora_alpha=16)
    assert cfg.use_lora is True
    assert cfg.lora_r == 8

    with pytest.raises(ValueError, match="lora_r"):
        DistillationConfig(use_lora=True, lora_r=0)
