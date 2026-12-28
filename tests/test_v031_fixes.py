"""Unit tests for v0.3.1 math guards: trace-normalized PCA, RoPE head_dim guard, and warnings."""

import pytest
import torch

from weightshift import CompressionConfig, TargetConfig, compress_init
from weightshift.adapters import MinimalGPT, MinimalGPTAdapter, MinimalGPTConfig
from weightshift.hooks import ActivationCollector
from weightshift.surgery import _head_flat_indices


def _teacher() -> MinimalGPTAdapter:
    torch.manual_seed(0)
    return MinimalGPTAdapter(
        MinimalGPT(
            MinimalGPTConfig(
                vocab_size=48,
                d_model=64,
                n_heads=8,
                n_kv_heads=2,
                intermediate_size=128,
                num_layers=3,
                max_seq_len=32,
            )
        )
    )


def test_trace_normalization_balances_loud_layers() -> None:
    teacher = _teacher()
    collector = ActivationCollector(teacher)
    # Layer 0 has unit variance along dim 0; layer 1 has 1000x energy along dim 1.
    c0 = torch.zeros((64, 64), dtype=torch.float64)
    c0[0, 0] = 1.0
    c1 = torch.zeros((64, 64), dtype=torch.float64)
    c1[1, 1] = 1_000_000.0
    collector.layer_residual_covs[0] = c0
    collector.layer_residual_covs[1] = c1
    collector.layer_residual_tokens = [1, 1, 0]
    collector.residual_tokens = 2

    raw = collector.normalized_covariance(eps=0.0, trace_normalize=False)
    assert raw[1, 1].item() / raw[0, 0].item() > 1e5

    balanced = collector.normalized_covariance(eps=0.0, trace_normalize=True)
    assert torch.isclose(balanced[0, 0], balanced[1, 1], rtol=1e-6)


def test_rope_head_dim_guard_and_paired_slicing() -> None:
    teacher = _teacher()  # head_dim = 8
    calib = [torch.randint(0, 48, (2, 8))]
    # d_model=32, n_heads=8 -> head_dim=4 != teacher head_dim=8
    bad_target = TargetConfig(
        d_model=32, n_heads=8, n_kv_heads=2, intermediate_size=64, num_layers=3
    )
    with pytest.raises(ValueError, match="RoPE"):
        compress_init(teacher, bad_target, calib)

    # Explicit opt-in slices symmetric split-half RoPE pairs.
    assert _head_flat_indices([0], teacher_head_dim=8, student_head_dim=4) == [0, 1, 4, 5]
    student, _ = compress_init(
        teacher,
        bad_target,
        calib,
        config=CompressionConfig(allow_head_dim_slice=True),
    )
    assert student.head_dim == 4


def test_untied_embedding_warning_emitted() -> None:
    teacher = _teacher()
    teacher.get_lm_head().weight = teacher.get_embed_tokens().weight
    calib = [torch.randint(0, teacher.vocab_size, (2, 8))]
    target = TargetConfig(
        d_model=32, n_heads=4, n_kv_heads=2, intermediate_size=64, num_layers=2
    )
    _, report = compress_init(teacher, target, calib)
    assert len(report.warnings) == 1
    assert "untying" in report.warnings[0]
