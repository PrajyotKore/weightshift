"""Adapter for Hugging Face CausalLM families (Llama, Qwen2, Mistral).

Uses lazy loading for ``transformers`` so core weightshift has zero hard dependency
on Hugging Face. Works with any model exposing the standard layout:
    model.model.embed_tokens
    model.model.layers[i].{input_layernorm, post_attention_layernorm}
    model.model.layers[i].self_attn.{q_proj, k_proj, v_proj, o_proj}
    model.model.layers[i].mlp.{gate_proj, up_proj, down_proj}
    model.model.norm
    model.lm_head
"""

from __future__ import annotations

import copy
from typing import Any

import torch.nn as nn

from weightshift.adapters.base import TransformerAdapter
from weightshift.config import TargetConfig


class HFCausalLMAdapter(TransformerAdapter):
    """Production adapter for LlamaForCausalLM, Qwen2ForCausalLM, and MistralForCausalLM."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__(model)
        if not hasattr(model, "config") or not hasattr(model, "model"):
            raise TypeError(
                "Expected a Hugging Face CausalLM module with `.config` and `.model` attributes."
            )

    @property
    def _cfg(self) -> Any:
        return self.model.config

    @property
    def d_model(self) -> int:
        return int(self._cfg.hidden_size)

    @property
    def n_heads(self) -> int:
        return int(self._cfg.num_attention_heads)

    @property
    def n_kv_heads(self) -> int:
        return int(getattr(self._cfg, "num_key_value_heads", self.n_heads))

    @property
    def head_dim(self) -> int:
        return int(getattr(self._cfg, "head_dim", self.d_model // self.n_heads))

    @property
    def intermediate_size(self) -> int:
        return int(self._cfg.intermediate_size)

    @property
    def num_layers(self) -> int:
        return int(self._cfg.num_hidden_layers)

    @property
    def vocab_size(self) -> int:
        return int(self._cfg.vocab_size)

    @property
    def max_seq_len(self) -> int:
        return int(getattr(self._cfg, "max_position_embeddings", 2048))

    def get_embed_tokens(self) -> nn.Embedding:
        return self.model.model.embed_tokens

    def get_final_norm(self) -> nn.Module:
        return self.model.model.norm

    def get_lm_head(self) -> nn.Linear:
        return self.model.lm_head

    def get_layer(self, idx: int) -> nn.Module:
        return self.model.model.layers[idx]

    def get_attn_norm(self, idx: int) -> nn.Module:
        return self.model.model.layers[idx].input_layernorm

    def get_mlp_norm(self, idx: int) -> nn.Module:
        return self.model.model.layers[idx].post_attention_layernorm

    def get_q_proj(self, idx: int) -> nn.Linear:
        return self.model.model.layers[idx].self_attn.q_proj

    def get_k_proj(self, idx: int) -> nn.Linear:
        return self.model.model.layers[idx].self_attn.k_proj

    def get_v_proj(self, idx: int) -> nn.Linear:
        return self.model.model.layers[idx].self_attn.v_proj

    def get_attn_out(self, idx: int) -> nn.Linear:
        return self.model.model.layers[idx].self_attn.o_proj

    def get_mlp_gate(self, idx: int) -> nn.Linear:
        return self.model.model.layers[idx].mlp.gate_proj

    def get_mlp_up(self, idx: int) -> nn.Linear:
        return self.model.model.layers[idx].mlp.up_proj

    def get_mlp_down(self, idx: int) -> nn.Linear:
        return self.model.model.layers[idx].mlp.down_proj

    def build_empty_student(self, target_config: TargetConfig) -> HFCausalLMAdapter:
        """Instantiate an empty HF CausalLM matching target_config.

        Unties ``tie_word_embeddings`` safely so projected embeddings and
        ``lm_head`` (which absorbs ``final_norm``) stay independent.
        """
        student_cfg = copy.deepcopy(self._cfg)
        student_cfg.hidden_size = target_config.d_model
        student_cfg.num_attention_heads = target_config.n_heads
        student_cfg.num_key_value_heads = target_config.n_kv_heads
        student_cfg.intermediate_size = target_config.intermediate_size
        student_cfg.num_hidden_layers = target_config.num_layers
        student_cfg.head_dim = target_config.head_dim
        if hasattr(student_cfg, "tie_word_embeddings"):
            student_cfg.tie_word_embeddings = False

        student_model = type(self.model)(student_cfg)
        return HFCausalLMAdapter(student_model)
