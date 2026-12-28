"""weightshift: Hybrid task-conditioned weight-transfer initialization library."""

from weightshift.api import compress_init, verify_rotation_equivalence
from weightshift.config import (
    CompressionConfig,
    CompressionReport,
    LayerReport,
    TargetConfig,
)
from weightshift.distill import (
    DistillationConfig,
    RecoveryReport,
    distill_recover,
    evaluate_ce,
    wrap_with_lora,
)
from weightshift.layernorm import CenteredRMSNorm, fold_layernorm_into_linears

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "compress_init",
    "verify_rotation_equivalence",
    "TargetConfig",
    "CompressionConfig",
    "CompressionReport",
    "LayerReport",
    "DistillationConfig",
    "RecoveryReport",
    "distill_recover",
    "evaluate_ce",
    "wrap_with_lora",
    "CenteredRMSNorm",
    "fold_layernorm_into_linears",
]
