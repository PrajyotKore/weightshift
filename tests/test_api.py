"""Phase 4 smoke test: API, report serialization, and zero-shot vs random check."""

from pathlib import Path

import torch
import torch.nn.functional as F

from weightshift import CompressionConfig, TargetConfig, compress_init
from weightshift.adapters import MinimalGPT, MinimalGPTAdapter, MinimalGPTConfig


def _make_sequence_data(
    num_batches: int, batch_size: int, seq_len: int, vocab_size: int, seed: int
) -> list[torch.Tensor]:
    # Learnable repeating modular pattern so a small teacher quickly lowers loss.
    g = torch.Generator().manual_seed(seed)
    batches: list[torch.Tensor] = []
    for _ in range(num_batches):
        starts = torch.randint(0, vocab_size, (batch_size, 1), generator=g)
        steps = torch.arange(seq_len).unsqueeze(0)
        seq = (starts + steps) % vocab_size
        batches.append(seq)
    return batches


def _train_ce(model: MinimalGPT, batches: list[torch.Tensor], steps: int, lr: float = 3e-3) -> None:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        x = batches[step % len(batches)]
        logits = model(x[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()


@torch.no_grad()
def _eval_ce(model: MinimalGPT, batches: list[torch.Tensor]) -> float:
    model.eval()
    losses = []
    for x in batches:
        logits = model(x[:, :-1])
        losses.append(
            F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1)).item()
        )
    return sum(losses) / len(losses)


def test_report_json_and_hybrid_beats_random_zero_shot(tmp_path: Path) -> None:
    torch.manual_seed(0)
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
    train_data = _make_sequence_data(8, batch_size=8, seq_len=17, vocab_size=vocab, seed=1)
    eval_data = _make_sequence_data(4, batch_size=8, seq_len=17, vocab_size=vocab, seed=99)

    _train_ce(teacher.model, train_data, steps=60, lr=5e-3)
    teacher_loss = _eval_ce(teacher.model, eval_data)

    target = TargetConfig(
        d_model=48, n_heads=6, n_kv_heads=3, intermediate_size=96, num_layers=3
    )
    student_hybrid, report = compress_init(teacher, target, train_data[:4])
    out_json = report.save_json(tmp_path / "report.json")
    assert out_json.exists()

    # Random baseline with identical student dimensions.
    torch.manual_seed(123)
    student_rand = teacher.build_empty_student(target)

    hybrid_loss = _eval_ce(student_hybrid.model, eval_data)
    rand_loss = _eval_ce(student_rand.model, eval_data)

    assert teacher_loss < 0.5
    assert hybrid_loss < rand_loss


def test_uniform_selection_needs_no_calibration() -> None:
    torch.manual_seed(0)
    teacher = MinimalGPTAdapter(
        MinimalGPT(
            MinimalGPTConfig(
                vocab_size=32,
                d_model=32,
                n_heads=4,
                n_kv_heads=2,
                intermediate_size=64,
                num_layers=2,
                max_seq_len=16,
            )
        )
    )
    target = TargetConfig(
        d_model=16, n_heads=2, n_kv_heads=1, intermediate_size=32, num_layers=2
    )
    cfg = CompressionConfig(
        residual_strategy="uniform_select",
        mlp_strategy="uniform_select",
        head_strategy="uniform_select",
        depth_strategy="uniform_select",
    )
    student, report = compress_init(teacher, target, calibration_loader=None, config=cfg)
    assert report.calibration_tokens == 0
    assert report.residual_explained_variance is None
    assert student.d_model == 16
