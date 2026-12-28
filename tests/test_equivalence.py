"""Phase 2 exit check: exact orthogonal rotation invariance (< 1e-4 max logit diff)."""

import torch

from weightshift import verify_rotation_equivalence
from weightshift.adapters import MinimalGPT, MinimalGPTAdapter, MinimalGPTConfig


def _make_teacher(seed: int = 42) -> MinimalGPTAdapter:
    torch.manual_seed(seed)
    cfg = MinimalGPTConfig(
        vocab_size=64,
        d_model=64,
        n_heads=8,
        n_kv_heads=2,  # Exercises GQA 4:1 ratio
        intermediate_size=128,
        num_layers=3,
        max_seq_len=32,
    )
    model = MinimalGPT(cfg)
    # Use non-trivial RMSNorm scales to prove folding actually runs.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_(0.5 + torch.rand_like(param))
    return MinimalGPTAdapter(model)


def test_random_orthogonal_rotation_preserves_logits() -> None:
    teacher = _make_teacher(seed=7)
    x = torch.randint(0, teacher.vocab_size, (4, 16))
    max_diff = verify_rotation_equivalence(teacher, x, atol=1e-4)
    assert max_diff < 1e-4


def test_pca_basis_rotation_preserves_logits() -> None:
    from weightshift.hooks import ActivationCollector
    from weightshift.scorers import compute_pca_basis
    from weightshift.surgery import fold_all_rmsnorms
    import copy

    teacher = _make_teacher(seed=13)
    x = torch.randint(0, teacher.vocab_size, (4, 16))

    folded = MinimalGPTAdapter(copy.deepcopy(teacher.model))
    fold_all_rmsnorms(folded)
    collector = ActivationCollector(folded)
    collector.collect([x], max_batches=1)
    Q, explained = compute_pca_basis(collector.normalized_covariance())

    assert abs(explained - 1.0) < 1e-9
    max_diff = verify_rotation_equivalence(teacher, x, Q=Q, atol=1e-4)
    assert max_diff < 1e-4
