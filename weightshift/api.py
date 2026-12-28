"""High-level public API for weightshift."""

from __future__ import annotations

import copy
from typing import Iterable

import torch

from weightshift.adapters.base import TransformerAdapter
from weightshift.config import (
    CompressionConfig,
    CompressionReport,
    LayerReport,
    TargetConfig,
)
from weightshift.hooks import ActivationCollector
from weightshift.scorers import (
    compute_pca_basis,
    topk_sorted_indices,
    uniform_indices,
)
from weightshift.surgery import (
    apply_orthogonal_rotation,
    build_selection_matrix,
    count_parameters,
    fold_all_rmsnorms,
    transfer_projected_weights,
)


def _extract_logits(out: object) -> torch.Tensor:
    return out.logits if hasattr(out, "logits") else out  # type: ignore[return-value]


def _validate_target_fits_teacher(
    teacher: TransformerAdapter, target: TargetConfig
) -> None:
    if target.d_model > teacher.d_model:
        raise ValueError(
            f"target d_model ({target.d_model}) exceeds teacher ({teacher.d_model})"
        )
    if target.n_kv_heads > teacher.n_kv_heads:
        raise ValueError(
            f"target n_kv_heads ({target.n_kv_heads}) exceeds teacher ({teacher.n_kv_heads})"
        )
    if target.n_heads > teacher.n_heads:
        raise ValueError(
            f"target n_heads ({target.n_heads}) exceeds teacher ({teacher.n_heads})"
        )
    if target.intermediate_size > teacher.intermediate_size:
        raise ValueError(
            f"target intermediate_size ({target.intermediate_size}) "
            f"exceeds teacher ({teacher.intermediate_size})"
        )
    if target.num_layers > teacher.num_layers:
        raise ValueError(
            f"target num_layers ({target.num_layers}) exceeds teacher ({teacher.num_layers})"
        )


def verify_rotation_equivalence(
    teacher_adapter: TransformerAdapter,
    sample_input_ids: torch.Tensor,
    Q: torch.Tensor | None = None,
    atol: float = 1e-4,
) -> float:
    """Verify exact orthogonal rotation invariance before any slicing occurs.

    Clones the teacher, folds RMSNorm scales, rotates by Q (or a random
    orthogonal matrix if omitted), and returns max absolute logit difference.
    """
    orig_model = teacher_adapter.model
    orig_model.eval()
    with torch.no_grad():
        orig_logits = _extract_logits(orig_model(sample_input_ids)).float()

    cloned_model = copy.deepcopy(orig_model)
    cloned_adapter = type(teacher_adapter)(cloned_model)
    fold_all_rmsnorms(cloned_adapter)

    if Q is None:
        g = torch.Generator().manual_seed(0)
        rand_mat = torch.randn(
            cloned_adapter.d_model,
            cloned_adapter.d_model,
            dtype=torch.float64,
            generator=g,
        )
        Q, _ = torch.linalg.qr(rand_mat)

    apply_orthogonal_rotation(cloned_adapter, Q)
    cloned_model.eval()
    with torch.no_grad():
        rot_logits = _extract_logits(cloned_model(sample_input_ids)).float()

    max_diff = float((orig_logits - rot_logits).abs().max().item())
    if max_diff > atol:
        raise AssertionError(
            f"Rotation equivalence check failed: max |diff| = {max_diff:.3e} > {atol:.3e}"
        )
    return max_diff


def compress_init(
    teacher_adapter: TransformerAdapter,
    target_config: TargetConfig,
    calibration_loader: Iterable[torch.Tensor | dict | tuple] | None = None,
    config: CompressionConfig | None = None,
) -> tuple[TransformerAdapter, CompressionReport]:
    """Build a smaller student initialized from a teacher via hybrid weight transfer.

    Does NOT mutate the caller's teacher model.

    Args:
        teacher_adapter: Adapter wrapping the pretrained teacher model.
        target_config: Desired student dimensions.
        calibration_loader: Task calibration batches (required for PCA or
            activation-magnitude strategies).
        config: Optional strategy configuration. Defaults to full hybrid mode.

    Returns:
        (student_adapter, CompressionReport)
    """
    cfg = config or CompressionConfig()
    _validate_target_fits_teacher(teacher_adapter, target_config)

    needs_calibration = (
        cfg.residual_strategy == "pca_slice"
        or cfg.mlp_strategy == "act_magnitude"
        or cfg.head_strategy == "act_magnitude"
        or cfg.depth_strategy == "block_importance"
    )
    if needs_calibration and calibration_loader is None:
        raise ValueError(
            "calibration_loader is required when using PCA or activation-based strategies."
        )

    # Clone teacher and fold RMSNorms up front so we run exactly one calibration pass
    # in the exact rotationally invariant basis.
    teacher_copy_model = copy.deepcopy(teacher_adapter.model)
    teacher_work = type(teacher_adapter)(teacher_copy_model)
    fold_all_rmsnorms(teacher_work)

    collector: ActivationCollector | None = None
    if needs_calibration and calibration_loader is not None:
        collector = ActivationCollector(teacher_work)
        dev = torch.device(cfg.device) if cfg.device else None
        collector.collect(
            calibration_loader,
            max_batches=cfg.max_calibration_batches,
            device=dev,
        )

    # 1. Choose residual projection matrix P (d_teacher x d_student).
    explained_var: float | None = None
    if cfg.residual_strategy == "pca_slice":
        assert collector is not None
        cov = collector.normalized_covariance(eps=cfg.covariance_eps)
        Q, explained_var = compute_pca_basis(cov, target_dim=target_config.d_model)
        residual_proj = Q[:, : target_config.d_model]
    elif cfg.residual_strategy == "uniform_select":
        kept_dims = uniform_indices(teacher_work.d_model, target_config.d_model)
        residual_proj = build_selection_matrix(teacher_work.d_model, kept_dims)
    else:
        if target_config.d_model != teacher_work.d_model:
            raise ValueError(
                "residual_strategy='none' requires target d_model == teacher d_model"
            )
        residual_proj = torch.eye(teacher_work.d_model, dtype=torch.float64)

    # 2. Choose kept layers (depth reduction).
    block_scores = (
        collector.block_importance_scores()
        if collector is not None
        else [1.0] * teacher_work.num_layers
    )
    if target_config.num_layers == teacher_work.num_layers or cfg.depth_strategy == "none":
        kept_layers = list(range(teacher_work.num_layers))
    elif cfg.depth_strategy == "block_importance":
        scores_t = torch.tensor(block_scores, dtype=torch.float64)
        kept_layers = topk_sorted_indices(scores_t, target_config.num_layers)
    else:
        kept_layers = uniform_indices(teacher_work.num_layers, target_config.num_layers)

    # 3. Choose kept KV head groups and MLP intermediate neurons per kept layer.
    kv_scores_all = collector.normalized_kv_scores() if collector is not None else None
    mlp_scores_all = collector.normalized_mlp_scores() if collector is not None else None

    kept_kv_per_layer: list[list[int]] = []
    kept_mlp_per_layer: list[list[int]] = []
    layer_reports: list[LayerReport] = []

    for t_idx in kept_layers:
        if cfg.head_strategy == "act_magnitude" and kv_scores_all is not None:
            kept_kv = topk_sorted_indices(kv_scores_all[t_idx], target_config.n_kv_heads)
        elif cfg.head_strategy == "uniform_select":
            kept_kv = uniform_indices(teacher_work.n_kv_heads, target_config.n_kv_heads)
        else:
            kept_kv = list(range(target_config.n_kv_heads))

        if cfg.mlp_strategy == "act_magnitude" and mlp_scores_all is not None:
            kept_mlp = topk_sorted_indices(
                mlp_scores_all[t_idx], target_config.intermediate_size
            )
        elif cfg.mlp_strategy == "uniform_select":
            kept_mlp = uniform_indices(
                teacher_work.intermediate_size, target_config.intermediate_size
            )
        else:
            kept_mlp = list(range(target_config.intermediate_size))

        kept_kv_per_layer.append(kept_kv)
        kept_mlp_per_layer.append(kept_mlp)
        layer_reports.append(
            LayerReport(
                layer_idx=t_idx,
                kept_kv_groups=kept_kv,
                kept_mlp_indices=kept_mlp,
                block_importance=round(float(block_scores[t_idx]), 6),
            )
        )

    # 4. Build empty student and execute coupled weight-space transfer.
    student_adapter = teacher_work.build_empty_student(target_config)
    # Sync transformers v5 strict config.layer_types with kept teacher layers.
    s_cfg = getattr(student_adapter.model, 'config', None)
    if s_cfg is not None and getattr(s_cfg, 'layer_types', None) is not None:
        orig_types = list(s_cfg.layer_types)
        if len(orig_types) == teacher_work.num_layers:
            s_cfg.layer_types = [orig_types[i] for i in kept_layers]
    transfer_projected_weights(
        teacher=teacher_work,
        student=student_adapter,
        residual_proj=residual_proj,
        kept_layers=kept_layers,
        kept_kv_groups_per_layer=kept_kv_per_layer,
        kept_mlp_indices_per_layer=kept_mlp_per_layer,
    )

    teacher_params = count_parameters(teacher_adapter.model)
    student_params = count_parameters(student_adapter.model)
    report = CompressionReport(
        teacher_params=teacher_params,
        student_params=student_params,
        compression_ratio=round(student_params / teacher_params, 4),
        residual_explained_variance=(
            round(explained_var, 6) if explained_var is not None else None
        ),
        kept_layers=kept_layers,
        calibration_tokens=collector.residual_tokens if collector is not None else 0,
        strategies={
            "residual": cfg.residual_strategy,
            "mlp": cfg.mlp_strategy,
            "head": cfg.head_strategy,
            "depth": cfg.depth_strategy,
        },
        layer_reports=layer_reports,
    )
    return student_adapter, report
