"""Tests for CE + KL logit distillation recovery trainer."""

import pytest
import torch

from weightshift import (
    DistillationConfig,
    TargetConfig,
    compress_init,
    distill_recover,
)
from weightshift.adapters import MinimalGPT, MinimalGPTAdapter, MinimalGPTConfig


def _make_seq_batches(n: int, vocab: int, seed: int) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [
        (torch.randint(0, vocab, (8, 1), generator=g) + torch.arange(17).unsqueeze(0)) % vocab
        for _ in range(n)
    ]


def test_distill_config_validation() -> None:
    with pytest.raises(ValueError, match="kl_alpha"):
        DistillationConfig(kl_alpha=1.5)
    with pytest.raises(ValueError, match="temperature"):
        DistillationConfig(temperature=0.0)


def test_distill_recover_improves_student_loss() -> None:
    torch.manual_seed(5)
    vocab = 32
    t_cfg = MinimalGPTConfig(
        vocab_size=vocab,
        d_model=64,
        n_heads=8,
        n_kv_heads=4,
        intermediate_size=128,
        num_layers=3,
        max_seq_len=24,
    )
    teacher = MinimalGPTAdapter(MinimalGPT(t_cfg))
    train_data = _make_seq_batches(6, vocab, seed=1)
    eval_data = _make_seq_batches(3, vocab, seed=2)

    # Train teacher briefly.
    distill_recover(
        teacher.model,
        train_data,
        eval_data,
        teacher=None,
        config=DistillationConfig(steps=40, lr=5e-3, kl_alpha=0.0, eval_every=20),
    )

    target = TargetConfig(
        d_model=32, n_heads=4, n_kv_heads=2, intermediate_size=64, num_layers=3
    )
    student, _ = compress_init(teacher, target, train_data[:4])
    report = distill_recover(
        student.model,
        train_data,
        eval_data,
        teacher=teacher.model,
        config=DistillationConfig(steps=30, lr=4e-3, kl_alpha=0.5, temperature=2.0, eval_every=15),
    )
    assert report.final_eval_loss < report.zero_shot_loss
    assert len(report.history) >= 3
