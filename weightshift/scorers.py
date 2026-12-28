"""Orthogonal PCA basis solver and structured importance selectors."""

from __future__ import annotations

import torch


def uniform_indices(source_size: int, target_size: int) -> list[int]:
    """Uniformly spaced unique indices matching Xu et al. (Weight Selection)."""
    if target_size <= 0 or target_size > source_size:
        raise ValueError(
            f"target_size ({target_size}) must be in [1, {source_size}]"
        )
    if target_size == source_size:
        return list(range(source_size))
    if target_size == 1:
        return [0]
    step = (source_size - 1) / (target_size - 1)
    chosen = [int(round(i * step)) for i in range(target_size)]
    # Guarantee strict uniqueness if rounding ever collides.
    seen: set[int] = set()
    result: list[int] = []
    for idx in chosen:
        while idx in seen and idx + 1 < source_size:
            idx += 1
        while idx in seen and idx - 1 >= 0:
            idx -= 1
        seen.add(idx)
        result.append(idx)
    return sorted(result)


def topk_sorted_indices(scores: torch.Tensor, target_size: int) -> list[int]:
    """Return top-k indices sorted in ascending order to preserve structural order."""
    if scores.ndim != 1:
        raise ValueError(f"scores must be 1D, got shape {tuple(scores.shape)}")
    source_size = scores.shape[0]
    if target_size <= 0 or target_size > source_size:
        raise ValueError(
            f"target_size ({target_size}) must be in [1, {source_size}]"
        )
    if target_size == source_size:
        return list(range(source_size))
    _, top_idx = torch.topk(scores, k=target_size, largest=True, sorted=False)
    return sorted(top_idx.tolist())


def compute_pca_basis(
    cov: torch.Tensor, target_dim: int | None = None
) -> tuple[torch.Tensor, float]:
    """Compute orthogonal PCA eigenvectors sorted by descending eigenvalue.

    Args:
        cov: Symmetric positive semi-definite covariance matrix (d x d).
        target_dim: Optional number of top principal components to report variance for.

    Returns:
        Tuple (Q, explained_variance_ratio) where Q has shape (d, d) and Q^T Q = I.
    """
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"cov must be square 2D matrix, got {tuple(cov.shape)}")

    evals, evecs = torch.linalg.eigh(cov.to(torch.float64))
    # Reverse to descending eigenvalue order.
    evals = torch.flip(evals, dims=[0]).clamp(min=0.0)
    Q = torch.flip(evecs, dims=[1])

    total_var = float(evals.sum().item())
    k = cov.shape[0] if target_dim is None else min(target_dim, cov.shape[0])
    if total_var <= 0.0:
        explained = 1.0
    else:
        explained = float(evals[:k].sum().item() / total_var)

    return Q, explained


def expand_kv_groups_to_query_heads(
    kept_kv_groups: list[int], n_heads: int, n_kv_heads: int
) -> list[int]:
    """Expand selected KV-group indices to matching query-head indices for GQA."""
    groups_per_kv = n_heads // n_kv_heads
    q_heads: list[int] = []
    for kv_idx in kept_kv_groups:
        start = kv_idx * groups_per_kv
        q_heads.extend(range(start, start + groups_per_kv))
    return q_heads


def expand_heads_to_feature_indices(
    head_indices: list[int], head_dim: int
) -> list[int]:
    """Expand head indices into flat channel indices of size len(head_indices) * head_dim."""
    out: list[int] = []
    for h in head_indices:
        start = h * head_dim
        out.extend(range(start, start + head_dim))
    return out
