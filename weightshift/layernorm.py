"""LayerNorm -> CenteredRMSNorm folding utilities for GPT-2, ViT, and BERT models.

Standard LayerNorm computes:
    y = ((x - mean(x)) / sqrt(var(x) + eps)) * gamma + beta

By folding ``gamma`` and ``beta`` into the adjacent downstream Linear layer(s),
LayerNorm reduces to a pure mean-centered RMSNorm that commutes with orthogonal
rotations on zero-mean representations (exact mathematical equivalence before slicing).
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class CenteredRMSNorm(nn.Module):
    """Parameter-free mean-centered RMSNorm (exact equivalent of affine-folded LayerNorm)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        x_centered = x_f - x_f.mean(dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(x_centered.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_centered * inv_rms).to(x.dtype)


@torch.no_grad()
def fold_layernorm_into_linears(
    layer_norm: nn.LayerNorm,
    downstream_linears: Sequence[nn.Linear],
) -> CenteredRMSNorm:
    """Fold a LayerNorm's affine (gamma, beta) into one or more following Linear layers.

    For each downstream Linear ``y = x W^T + b``:
        b_new = b + W @ beta
        W_new = W * diag(gamma)

    Returns a parameter-free ``CenteredRMSNorm`` that produces identical outputs
    when swapped in place of ``layer_norm``.
    """
    if not downstream_linears:
        raise ValueError("downstream_linears must be non-empty")

    gamma = (
        layer_norm.weight.data.to(torch.float64)
        if layer_norm.weight is not None
        else torch.ones(layer_norm.normalized_shape[0], dtype=torch.float64)
    )
    beta = (
        layer_norm.bias.data.to(torch.float64)
        if layer_norm.bias is not None
        else torch.zeros(layer_norm.normalized_shape[0], dtype=torch.float64)
    )

    for lin in downstream_linears:
        w64 = lin.weight.data.to(device="cpu", dtype=torch.float64)
        gamma_cpu = gamma.to(device="cpu")
        beta_cpu = beta.to(device="cpu")

        # Shift bias by W @ beta before scaling W by gamma.
        bias_shift = w64 @ beta_cpu
        if lin.bias is None:
            lin.bias = nn.Parameter(
                bias_shift.to(device=lin.weight.device, dtype=lin.weight.dtype)
            )
        else:
            b64 = lin.bias.data.to(device="cpu", dtype=torch.float64)
            lin.bias.data.copy_(
                (b64 + bias_shift).to(device=lin.bias.device, dtype=lin.bias.dtype)
            )

        w_new = w64 * gamma_cpu.unsqueeze(0)
        lin.weight.data.copy_(
            w_new.to(device=lin.weight.device, dtype=lin.weight.dtype)
        )

    return CenteredRMSNorm(dim=layer_norm.normalized_shape[0], eps=layer_norm.eps)
