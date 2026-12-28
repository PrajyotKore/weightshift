"""Runnable benchmark: Random Init vs Uniform Selection vs Hybrid vs Hybrid + KL.

Run with:
    python examples/benchmark_recovery.py
"""

from __future__ import annotations

import torch

from weightshift import (
    CompressionConfig,
    DistillationConfig,
    TargetConfig,
    compress_init,
    distill_recover,
    verify_rotation_equivalence,
)
from weightshift.adapters import MinimalGPT, MinimalGPTAdapter, MinimalGPTConfig


def make_batches(
    num_batches: int, batch_size: int, seq_len: int, vocab_size: int, seed: int
) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [
        (torch.randint(0, vocab_size, (batch_size, 1), generator=g) + torch.arange(seq_len).unsqueeze(0))
        % vocab_size
        for _ in range(num_batches)
    ]


def main() -> None:
    torch.manual_seed(0)
    vocab = 32
    teacher_cfg = MinimalGPTConfig(
        vocab_size=vocab,
        d_model=64,
        n_heads=8,
        n_kv_heads=4,
        intermediate_size=128,
        num_layers=4,
        max_seq_len=24,
    )
    teacher = MinimalGPTAdapter(MinimalGPT(teacher_cfg))
    train_data = make_batches(12, batch_size=8, seq_len=17, vocab_size=vocab, seed=42)
    eval_data = make_batches(6, batch_size=8, seq_len=17, vocab_size=vocab, seed=7)

    # Train teacher first.
    t_rep = distill_recover(
        teacher.model,
        train_data,
        eval_data,
        teacher=None,
        config=DistillationConfig(steps=80, lr=5e-3, kl_alpha=0.0, eval_every=80),
    )
    eq_diff = verify_rotation_equivalence(teacher, eval_data[0][:2, :12])
    print(f"Teacher eval CE loss: {t_rep.final_eval_loss:.4f} | Rotation max |diff|: {eq_diff:.2e}")

    target = TargetConfig(
        d_model=48, n_heads=6, n_kv_heads=3, intermediate_size=96, num_layers=4
    )
    ce_cfg = DistillationConfig(steps=25, lr=4e-3, kl_alpha=0.0, eval_every=25)
    kl_cfg = DistillationConfig(steps=25, lr=4e-3, kl_alpha=0.5, temperature=2.0, eval_every=25)

    # 1. Random init student
    torch.manual_seed(99)
    rand_student = teacher.build_empty_student(target)
    r_rep = distill_recover(rand_student.model, train_data, eval_data, config=ce_cfg)

    # 2. Uniform Weight Selection (data-free)
    uniform_cfg = CompressionConfig(
        residual_strategy="uniform_select",
        mlp_strategy="uniform_select",
        head_strategy="uniform_select",
        depth_strategy="uniform_select",
    )
    uni_student, _ = compress_init(teacher, target, None, config=uniform_cfg)
    u_rep = distill_recover(uni_student.model, train_data, eval_data, config=ce_cfg)

    # 3. Hybrid weightshift (CE recovery)
    hyb_student, hyb_report = compress_init(teacher, target, train_data[:6])
    h_rep = distill_recover(hyb_student.model, train_data, eval_data, config=ce_cfg)

    # 4. Hybrid weightshift (CE + KL distillation recovery)
    hyb_kl_student, _ = compress_init(teacher, target, train_data[:6])
    hkl_rep = distill_recover(
        hyb_kl_student.model, train_data, eval_data, teacher=teacher.model, config=kl_cfg
    )

    print(
        f"Compression ratio: {hyb_report.compression_ratio:.2%} "
        f"({hyb_report.teacher_params:,} -> {hyb_report.student_params:,} params) | "
        f"PCA explained var: {hyb_report.residual_explained_variance:.4f}"
    )
    print(f"{'Method':<28} | {'Zero-Shot CE':>12} | {'After 25 Steps':>14}")
    print("-" * 62)
    print(f"{'Random Init (CE)':<28} | {r_rep.zero_shot_loss:>12.4f} | {r_rep.final_eval_loss:>14.4f}")
    print(f"{'Uniform Selection (CE)':<28} | {u_rep.zero_shot_loss:>12.4f} | {u_rep.final_eval_loss:>14.4f}")
    print(f"{'Hybrid weightshift (CE)':<28} | {h_rep.zero_shot_loss:>12.4f} | {h_rep.final_eval_loss:>14.4f}")
    print(f"{'Hybrid weightshift (CE+KL)':<28} | {hkl_rep.zero_shot_loss:>12.4f} | {hkl_rep.final_eval_loss:>14.4f}")


if __name__ == "__main__":
    main()
