"""Typed configuration and structured report schemas for weightshift."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

ResidualStrategy = Literal["pca_slice", "uniform_select", "none"]
MLPStrategy = Literal["act_magnitude", "uniform_select", "none"]
HeadStrategy = Literal["act_magnitude", "uniform_select", "none"]
DepthStrategy = Literal["block_importance", "uniform_select", "none"]


@dataclass(frozen=True)
class TargetConfig:
    """Target dimensions for the compressed student Transformer."""

    d_model: int
    n_heads: int
    n_kv_heads: int
    intermediate_size: int
    num_layers: int

    def __post_init__(self) -> None:
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.n_heads <= 0 or self.n_kv_heads <= 0:
            raise ValueError("n_heads and n_kv_heads must be positive")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by "
                f"n_kv_heads ({self.n_kv_heads})"
            )
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by "
                f"n_heads ({self.n_heads})"
            )
        if self.intermediate_size <= 0:
            raise ValueError(
                f"intermediate_size must be positive, got {self.intermediate_size}"
            )
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


@dataclass(frozen=True)
class CompressionConfig:
    """Strategy settings controlling how each Transformer zone is compressed."""

    residual_strategy: ResidualStrategy = "pca_slice"
    mlp_strategy: MLPStrategy = "act_magnitude"
    head_strategy: HeadStrategy = "act_magnitude"
    depth_strategy: DepthStrategy = "block_importance"
    max_calibration_batches: int = 32
    covariance_eps: float = 1e-6
    trace_normalize_covariance: bool = True
    allow_head_dim_slice: bool = False
    device: str | None = None
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.max_calibration_batches <= 0:
            raise ValueError("max_calibration_batches must be positive")


@dataclass
class LayerReport:
    """Per-layer diagnostics emitted by weightshift."""

    layer_idx: int
    kept_kv_groups: list[int] = field(default_factory=list)
    kept_mlp_indices: list[int] = field(default_factory=list)
    block_importance: float | None = None


@dataclass
class CompressionReport:
    """Structured summary of a compress_init() run."""

    teacher_params: int
    student_params: int
    compression_ratio: float
    residual_explained_variance: float | None
    kept_layers: list[int]
    calibration_tokens: int
    strategies: dict[str, str]
    layer_reports: list[LayerReport] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out
