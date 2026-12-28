"""Streaming forward hooks for task-conditioned calibration statistics."""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn.functional as F

from weightshift.adapters.base import TransformerAdapter


class ActivationCollector:
    """Collects streaming statistics with bounded memory (no full activation dumps).

    Tracks:
    - Per-layer residual-stream uncentered covariance (d_model x d_model) in float64
      so layers can be trace-normalized before pooling (prevents loud late layers
      from dominating the global PCA basis Q).
    - Per-layer MLP intermediate activation mean squared scores (intermediate_size,)
    - Per-layer KV-group attention output L2 scores (n_kv_heads,)
    - Per-layer block importance scores via mean cosine distance (1 - cos(in, out))
    """

    def __init__(self, adapter: TransformerAdapter) -> None:
        self.adapter = adapter
        self.n_layers = adapter.num_layers
        self.d_model = adapter.d_model
        self.n_kv_heads = adapter.n_kv_heads
        self.n_heads = adapter.n_heads
        self.head_dim = adapter.head_dim
        self.intermediate_size = adapter.intermediate_size

        # Per-layer float64 accumulation prevents loud layers from hijacking PCA.
        self.layer_residual_covs = [
            torch.zeros((self.d_model, self.d_model), dtype=torch.float64)
            for _ in range(self.n_layers)
        ]
        self.layer_residual_tokens = [0 for _ in range(self.n_layers)]
        self.residual_tokens = 0

        self.mlp_scores = [
            torch.zeros(self.intermediate_size, dtype=torch.float64)
            for _ in range(self.n_layers)
        ]
        self.mlp_tokens = [0 for _ in range(self.n_layers)]

        self.kv_group_scores = [
            torch.zeros(self.n_kv_heads, dtype=torch.float64)
            for _ in range(self.n_layers)
        ]
        self.attn_tokens = [0 for _ in range(self.n_layers)]

        self.block_cos_dist = [0.0 for _ in range(self.n_layers)]
        self.block_tokens = [0 for _ in range(self.n_layers)]

        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def _register_hooks(self) -> None:
        groups_per_kv = self.n_heads // self.n_kv_heads

        for idx in range(self.n_layers):
            layer_mod = self.adapter.get_layer(idx)
            attn_norm = self.adapter.get_attn_norm(idx)
            mlp_norm = self.adapter.get_mlp_norm(idx)
            mlp_down = self.adapter.get_mlp_down(idx)
            attn_out = self.adapter.get_attn_out(idx)

            def make_residual_hook(layer_idx: int):
                def hook(_module: torch.nn.Module, _inp: tuple, out: torch.Tensor) -> None:
                    h = out.detach().reshape(-1, self.d_model).to(
                        device="cpu", dtype=torch.float64
                    )
                    self.layer_residual_covs[layer_idx] += h.T @ h
                    self.layer_residual_tokens[layer_idx] += h.shape[0]
                    self.residual_tokens += h.shape[0]

                return hook

            def make_mlp_hook(layer_idx: int):
                def hook(_module: torch.nn.Module, inp: tuple, _out: torch.Tensor) -> None:
                    h = inp[0].detach().reshape(-1, self.intermediate_size).to(
                        device="cpu", dtype=torch.float64
                    )
                    self.mlp_scores[layer_idx] += (h * h).sum(dim=0)
                    self.mlp_tokens[layer_idx] += h.shape[0]

                return hook

            def make_attn_hook(layer_idx: int):
                def hook(_module: torch.nn.Module, inp: tuple, _out: torch.Tensor) -> None:
                    h = inp[0].detach().reshape(
                        -1, self.n_kv_heads, groups_per_kv, self.head_dim
                    ).to(device="cpu", dtype=torch.float64)
                    energy = (h * h).sum(dim=(0, 2, 3))
                    self.kv_group_scores[layer_idx] += energy
                    self.attn_tokens[layer_idx] += h.shape[0]

                return hook

            def make_block_hook(layer_idx: int):
                def hook(_module: torch.nn.Module, inp: tuple, out: torch.Tensor) -> None:
                    x_in = inp[0].detach().reshape(-1, self.d_model).float()
                    x_out = (out[0] if isinstance(out, tuple) else out).detach().reshape(
                        -1, self.d_model
                    ).float()
                    cos = F.cosine_similarity(x_in, x_out, dim=-1, eps=1e-8)
                    self.block_cos_dist[layer_idx] += (1.0 - cos).sum().item()
                    self.block_tokens[layer_idx] += x_in.shape[0]

                return hook

            self._handles.append(attn_norm.register_forward_hook(make_residual_hook(idx)))
            self._handles.append(mlp_norm.register_forward_hook(make_residual_hook(idx)))
            self._handles.append(mlp_down.register_forward_hook(make_mlp_hook(idx)))
            self._handles.append(attn_out.register_forward_hook(make_attn_hook(idx)))
            self._handles.append(layer_mod.register_forward_hook(make_block_hook(idx)))

    def _remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    @torch.no_grad()
    def collect(
        self,
        calibration_loader: Iterable[torch.Tensor | dict | tuple],
        max_batches: int = 32,
        device: torch.device | None = None,
    ) -> None:
        """Run forward passes on calibration data and accumulate stats."""
        model = self.adapter.model
        was_training = model.training
        model.eval()
        target_device = device or next(model.parameters()).device

        self._register_hooks()
        try:
            for batch_idx, batch in enumerate(calibration_loader):
                if batch_idx >= max_batches:
                    break
                if isinstance(batch, dict):
                    inputs = {
                        k: v.to(target_device) if torch.is_tensor(v) else v
                        for k, v in batch.items()
                    }
                    model(**inputs)
                elif isinstance(batch, (tuple, list)):
                    model(batch[0].to(target_device))
                else:
                    model(batch.to(target_device))
        finally:
            self._remove_hooks()
            if was_training:
                model.train()

        if self.residual_tokens == 0:
            raise RuntimeError(
                "Calibration loader yielded zero tokens; cannot compute activation stats."
            )

    def normalized_covariance(
        self, eps: float = 1e-6, trace_normalize: bool = True
    ) -> torch.Tensor:
        """Return pooled residual covariance, optionally trace-normalized per layer.

        When ``trace_normalize=True``, every layer contributes equal total variance
        (unit trace) to the global PCA basis, preventing high-norm late layers from
        dominating early layers.
        """
        pooled = torch.zeros((self.d_model, self.d_model), dtype=torch.float64)
        if trace_normalize:
            active = 0
            for cov_l, tok_l in zip(self.layer_residual_covs, self.layer_residual_tokens):
                if tok_l <= 0:
                    continue
                c = cov_l / float(tok_l)
                tr = float(torch.trace(c).item())
                if tr > 0.0:
                    c = c / tr
                pooled += c
                active += 1
            if active > 0:
                pooled = pooled / float(active)
        else:
            for cov_l in self.layer_residual_covs:
                pooled += cov_l
            pooled = pooled / float(self.residual_tokens)

        # Symmetrize to guard against floating-point asymmetry.
        pooled = 0.5 * (pooled + pooled.T)
        if eps > 0:
            pooled = pooled + eps * torch.eye(self.d_model, dtype=torch.float64)
        return pooled

    def normalized_mlp_scores(self) -> list[torch.Tensor]:
        return [s / max(1, t) for s, t in zip(self.mlp_scores, self.mlp_tokens)]

    def normalized_kv_scores(self) -> list[torch.Tensor]:
        return [s / max(1, t) for s, t in zip(self.kv_group_scores, self.attn_tokens)]

    def block_importance_scores(self) -> list[float]:
        return [d / max(1, t) for d, t in zip(self.block_cos_dist, self.block_tokens)]
