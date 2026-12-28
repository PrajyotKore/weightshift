"""Abstract adapter protocol for wiring any RMSNorm + SwiGLU Transformer family."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch.nn as nn

from weightshift.config import TargetConfig


class TransformerAdapter(ABC):
    """Uniform read/build interface decoupling weightshift from model internals.

    To add support for Llama, Qwen2, Mistral, or Gemma, subclass this interface
    and map its module attributes to the getters below.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    @property
    @abstractmethod
    def d_model(self) -> int: ...

    @property
    @abstractmethod
    def n_heads(self) -> int: ...

    @property
    @abstractmethod
    def n_kv_heads(self) -> int: ...

    @property
    @abstractmethod
    def head_dim(self) -> int: ...

    @property
    @abstractmethod
    def intermediate_size(self) -> int: ...

    @property
    @abstractmethod
    def num_layers(self) -> int: ...

    @property
    @abstractmethod
    def vocab_size(self) -> int: ...

    @property
    @abstractmethod
    def max_seq_len(self) -> int: ...

    @abstractmethod
    def get_embed_tokens(self) -> nn.Embedding: ...

    @abstractmethod
    def get_final_norm(self) -> nn.Module: ...

    @abstractmethod
    def get_lm_head(self) -> nn.Linear: ...

    @abstractmethod
    def get_layer(self, idx: int) -> nn.Module: ...

    @abstractmethod
    def get_attn_norm(self, idx: int) -> nn.Module: ...

    @abstractmethod
    def get_mlp_norm(self, idx: int) -> nn.Module: ...

    @abstractmethod
    def get_q_proj(self, idx: int) -> nn.Linear: ...

    @abstractmethod
    def get_k_proj(self, idx: int) -> nn.Linear: ...

    @abstractmethod
    def get_v_proj(self, idx: int) -> nn.Linear: ...

    @abstractmethod
    def get_attn_out(self, idx: int) -> nn.Linear: ...

    @abstractmethod
    def get_mlp_gate(self, idx: int) -> nn.Linear: ...

    @abstractmethod
    def get_mlp_up(self, idx: int) -> nn.Linear: ...

    @abstractmethod
    def get_mlp_down(self, idx: int) -> nn.Linear: ...

    @abstractmethod
    def build_empty_student(self, target_config: TargetConfig) -> TransformerAdapter:
        """Instantiate an uninitialized/empty student matching target_config."""
        ...
