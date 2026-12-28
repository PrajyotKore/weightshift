"""Phase 3 tests: coupled shape integrity, SwiGLU/GQA sync, depth drop, grads."""

import pytest
import torch

from weightshift import CompressionConfig, TargetConfig, compress_init
from weightshift.adapters import MinimalGPT, MinimalGPTAdapter, MinimalGPTConfig
from weightshift.scorers import expand_kv_groups_to_query_heads, uniform_indices


def _teacher() -> MinimalGPTAdapter:
    torch.manual_seed(0)
    cfg = MinimalGPTConfig(
        vocab_size=64,
        d_model=64,
        n_heads=8,
        n_kv_heads=4,
        intermediate_size=128,
        num_layers=4,
        max_seq_len=32,
    )
    return MinimalGPTAdapter(MinimalGPT(cfg))


def test_uniform_indices_unique_and_sorted() -> None:
    idx = uniform_indices(16, 6)
    assert len(idx) == 6
    assert idx == sorted(set(idx))
    assert idx[0] == 0 and idx[-1] == 15


def test_expand_kv_groups_gqa() -> None:
    assert expand_kv_groups_to_query_heads([1, 3], n_heads=8, n_kv_heads=4) == [
        2,
        3,
        6,
        7,
    ]


def test_hybrid_width_and_depth_compression_shapes_and_backward() -> None:
    teacher = _teacher()
    calib = [torch.randint(0, 64, (4, 16)) for _ in range(4)]
    target = TargetConfig(
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        intermediate_size=64,
        num_layers=2,
    )
    student, report = compress_init(teacher, target, calib)

    assert student.d_model == 32
    assert student.n_heads == 4
    assert student.n_kv_heads == 2
    assert student.intermediate_size == 64
    assert student.num_layers == 2
    assert report.student_params < report.teacher_params
    assert report.residual_explained_variance is not None
    assert 0.0 < report.residual_explained_variance <= 1.0
    assert len(report.kept_layers) == 2

    # Forward + backward pass must be finite with no NaNs.
    x = torch.randint(0, 64, (2, 16))
    logits = student.model(x)
    assert logits.shape == (2, 16, 64)
    loss = logits.pow(2).mean()
    loss.backward()
    for p in student.model.parameters():
        assert torch.isfinite(p).all()
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_teacher_not_mutated() -> None:
    teacher = _teacher()
    snap = {k: v.clone() for k, v in teacher.model.state_dict().items()}
    calib = [torch.randint(0, 64, (2, 12))]
    target = TargetConfig(
        d_model=32, n_heads=4, n_kv_heads=2, intermediate_size=64, num_layers=3
    )
    compress_init(teacher, target, calib)
    for k, v in teacher.model.state_dict().items():
        assert torch.equal(v, snap[k]), f"Teacher parameter {k} was mutated!"


def test_validation_rejects_larger_student() -> None:
    teacher = _teacher()
    bad_target = TargetConfig(
        d_model=128, n_heads=8, n_kv_heads=4, intermediate_size=128, num_layers=4
    )
    with pytest.raises(ValueError, match="exceeds teacher"):
        compress_init(teacher, bad_target, config=CompressionConfig(
            residual_strategy="uniform_select",
            mlp_strategy="uniform_select",
            head_strategy="uniform_select",
            depth_strategy="uniform_select",
        ))
