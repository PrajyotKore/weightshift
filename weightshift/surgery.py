"""Core weight-space surgery: RMSNorm folding, orthogonal rotation, and coupled slicing."""

from __future__ import annotations

import torch
import torch.nn as nn

from weightshift.adapters.base import TransformerAdapter
from weightshift.scorers import expand_kv_groups_to_query_heads


def _fold_norm_into_linear(norm_weight: torch.Tensor, linear: nn.Linear) -> None:
    """Fold RMSNorm scale gamma into a following Linear weight W <- W * diag(gamma)."""
    scale = norm_weight.to(device=linear.weight.device, dtype=torch.float64)
    w = linear.weight.data.to(torch.float64) * scale.unsqueeze(0)
    linear.weight.data.copy_(w.to(linear.weight.dtype))


def _is_tied_embed_and_head(adapter: TransformerAdapter) -> bool:
    """Check whether embed_tokens.weight and lm_head.weight share the same storage."""
    emb_w = adapter.get_embed_tokens().weight
    head_w = adapter.get_lm_head().weight
    return emb_w is head_w or emb_w.data_ptr() == head_w.data_ptr()


@torch.no_grad()
def fold_all_rmsnorms(adapter: TransformerAdapter) -> None:
    """Fold every RMSNorm weight vector into its adjacent downstream projections.

    After folding, every RMSNorm weight is identically 1.0, turning each norm
    into pure radial scaling that commutes with any orthogonal matrix Q.

    Note:
        If embed_tokens and lm_head share tied weights, lm_head is untied
        before folding final_norm so the input embedding is not corrupted.
    """
    if _is_tied_embed_and_head(adapter):
        head = adapter.get_lm_head()
        head.weight = nn.Parameter(head.weight.data.clone())

    for idx in range(adapter.num_layers):
        attn_norm = adapter.get_attn_norm(idx)
        gamma_attn = attn_norm.weight.data.clone()
        _fold_norm_into_linear(gamma_attn, adapter.get_q_proj(idx))
        _fold_norm_into_linear(gamma_attn, adapter.get_k_proj(idx))
        _fold_norm_into_linear(gamma_attn, adapter.get_v_proj(idx))
        attn_norm.weight.data.fill_(1.0)

        mlp_norm = adapter.get_mlp_norm(idx)
        gamma_mlp = mlp_norm.weight.data.clone()
        _fold_norm_into_linear(gamma_mlp, adapter.get_mlp_gate(idx))
        _fold_norm_into_linear(gamma_mlp, adapter.get_mlp_up(idx))
        mlp_norm.weight.data.fill_(1.0)

    final_norm = adapter.get_final_norm()
    _fold_norm_into_linear(final_norm.weight.data.clone(), adapter.get_lm_head())
    final_norm.weight.data.fill_(1.0)


@torch.no_grad()
def apply_orthogonal_rotation(
    adapter: TransformerAdapter, Q: torch.Tensor
) -> None:
    """Rotate an already RMSNorm-folded Transformer in-place by orthogonal Q (d x d).

    Because Q^T Q = Q Q^T = I and every RMSNorm has unit weights, this operation
    is mathematically function-preserving (logits unchanged up to float precision).
    """
    d = adapter.d_model
    if Q.shape != (d, d):
        raise ValueError(f"Expected Q of shape ({d}, {d}), got {tuple(Q.shape)}")

    Q64 = Q.to(dtype=torch.float64, device="cpu")
    Qt64 = Q64.T

    def rot_embed(emb: nn.Embedding) -> None:
        w = emb.weight.data.to(device="cpu", dtype=torch.float64)
        emb.weight.data.copy_((w @ Q64).to(device=emb.weight.device, dtype=emb.weight.dtype))

    def rot_in(lin: nn.Linear) -> None:
        # y = x W^T + b  =>  (x Q)(W Q)^T + b = x W^T + b  (bias unchanged!)
        w = lin.weight.data.to(device="cpu", dtype=torch.float64)
        lin.weight.data.copy_((w @ Q64).to(device=lin.weight.device, dtype=lin.weight.dtype))

    def rot_out(lin: nn.Linear) -> None:
        # (h W^T + b) Q = h (Q^T W)^T + (b Q)
        w = lin.weight.data.to(device="cpu", dtype=torch.float64)
        lin.weight.data.copy_((Qt64 @ w).to(device=lin.weight.device, dtype=lin.weight.dtype))
        if lin.bias is not None:
            b = lin.bias.data.to(device="cpu", dtype=torch.float64)
            lin.bias.data.copy_((b @ Q64).to(device=lin.bias.device, dtype=lin.bias.dtype))

    tied = _is_tied_embed_and_head(adapter)
    rot_embed(adapter.get_embed_tokens())
    for idx in range(adapter.num_layers):
        rot_in(adapter.get_q_proj(idx))
        rot_in(adapter.get_k_proj(idx))
        rot_in(adapter.get_v_proj(idx))
        rot_out(adapter.get_attn_out(idx))
        rot_in(adapter.get_mlp_gate(idx))
        rot_in(adapter.get_mlp_up(idx))
        rot_out(adapter.get_mlp_down(idx))
    if not tied:
        rot_in(adapter.get_lm_head())


def _head_flat_indices(
    kept_heads: list[int], teacher_head_dim: int, student_head_dim: int
) -> list[int]:
    rows: list[int] = []
    for h in kept_heads:
        start = h * teacher_head_dim
        rows.extend(range(start, start + student_head_dim))
    return rows


def _copy_linear_bias(
    src: nn.Linear,
    dst: nn.Linear,
    row_indices: torch.Tensor | None = None,
    out_proj: torch.Tensor | None = None,
) -> None:
    """Safely transfer and slice/project optional Linear biases."""
    if dst.bias is None:
        return
    if src.bias is None:
        dst.bias.data.zero_()
        return
    b = src.bias.data.to(device="cpu", dtype=torch.float64)
    if row_indices is not None:
        b = b.index_select(0, row_indices)
    if out_proj is not None:
        b = b @ out_proj
    dst.bias.data.copy_(b.to(device=dst.bias.device, dtype=dst.bias.dtype))


@torch.no_grad()
def transfer_projected_weights(
    teacher: TransformerAdapter,
    student: TransformerAdapter,
    residual_proj: torch.Tensor,
    kept_layers: list[int],
    kept_kv_groups_per_layer: list[list[int]],
    kept_mlp_indices_per_layer: list[list[int]],
) -> None:
    """Populate student weights from RMSNorm-folded teacher using coupled projections.

    Supports both bias-free (Llama/Mistral) and biased (Qwen2) projections,
    as well as tied word embeddings (untied safely during transfer).
    """
    d_t, d_s = teacher.d_model, student.d_model
    if residual_proj.shape != (d_t, d_s):
        raise ValueError(
            f"Expected residual_proj of shape ({d_t}, {d_s}), got {tuple(residual_proj.shape)}"
        )
    if student.head_dim > teacher.head_dim:
        raise ValueError(
            f"student head_dim ({student.head_dim}) cannot exceed "
            f"teacher head_dim ({teacher.head_dim})"
        )

    P = residual_proj.to(dtype=torch.float64, device="cpu")
    Pt = P.T

    def copy_embed(src: nn.Embedding, dst: nn.Embedding) -> None:
        w = src.weight.data.to(device="cpu", dtype=torch.float64)
        dst.weight.data.copy_((w @ P).to(device=dst.weight.device, dtype=dst.weight.dtype))

    def copy_lm_head(src: nn.Linear, dst: nn.Linear) -> None:
        w = src.weight.data.to(device="cpu", dtype=torch.float64)
        dst.weight.data.copy_((w @ P).to(device=dst.weight.device, dtype=dst.weight.dtype))
        _copy_linear_bias(src, dst)

    copy_embed(teacher.get_embed_tokens(), student.get_embed_tokens())
    student.get_final_norm().weight.data.fill_(1.0)
    copy_lm_head(teacher.get_lm_head(), student.get_lm_head())

    teacher_rep = teacher.n_heads // teacher.n_kv_heads
    student_rep = student.n_heads // student.n_kv_heads

    for s_idx, t_idx in enumerate(kept_layers):
        kept_kv = kept_kv_groups_per_layer[s_idx]
        if len(kept_kv) != student.n_kv_heads:
            raise ValueError(
                f"Layer {s_idx}: expected {student.n_kv_heads} KV groups, got {len(kept_kv)}"
            )

        if student_rep == teacher_rep:
            kept_q = expand_kv_groups_to_query_heads(
                kept_kv, teacher.n_heads, teacher.n_kv_heads
            )
        elif student_rep < teacher_rep:
            kept_q = []
            for kv_i in kept_kv:
                start = kv_i * teacher_rep
                kept_q.extend(range(start, start + student_rep))
        else:
            raise ValueError(
                f"student GQA ratio ({student_rep}) cannot exceed teacher ratio ({teacher_rep})"
            )

        q_idx_t = torch.tensor(
            _head_flat_indices(kept_q, teacher.head_dim, student.head_dim),
            dtype=torch.long,
            device="cpu",
        )
        kv_idx_t = torch.tensor(
            _head_flat_indices(kept_kv, teacher.head_dim, student.head_dim),
            dtype=torch.long,
            device="cpu",
        )
        mlp_idx_t = torch.tensor(
            kept_mlp_indices_per_layer[s_idx], dtype=torch.long, device="cpu"
        )

        student.get_attn_norm(s_idx).weight.data.fill_(1.0)
        student.get_mlp_norm(s_idx).weight.data.fill_(1.0)

        # Attention projections (weights + optional biases for Qwen2-style layers)
        src_q, dst_q = teacher.get_q_proj(t_idx), student.get_q_proj(s_idx)
        src_k, dst_k = teacher.get_k_proj(t_idx), student.get_k_proj(s_idx)
        src_v, dst_v = teacher.get_v_proj(t_idx), student.get_v_proj(s_idx)
        src_o, dst_o = teacher.get_attn_out(t_idx), student.get_attn_out(s_idx)

        wq_s = src_q.weight.data.to(device="cpu", dtype=torch.float64).index_select(0, q_idx_t) @ P
        wk_s = src_k.weight.data.to(device="cpu", dtype=torch.float64).index_select(0, kv_idx_t) @ P
        wv_s = src_v.weight.data.to(device="cpu", dtype=torch.float64).index_select(0, kv_idx_t) @ P
        wo_s = Pt @ src_o.weight.data.to(device="cpu", dtype=torch.float64).index_select(1, q_idx_t)

        dst_q.weight.data.copy_(wq_s.to(device=dst_q.weight.device, dtype=dst_q.weight.dtype))
        dst_k.weight.data.copy_(wk_s.to(device=dst_k.weight.device, dtype=dst_k.weight.dtype))
        dst_v.weight.data.copy_(wv_s.to(device=dst_v.weight.device, dtype=dst_v.weight.dtype))
        dst_o.weight.data.copy_(wo_s.to(device=dst_o.weight.device, dtype=dst_o.weight.dtype))

        _copy_linear_bias(src_q, dst_q, row_indices=q_idx_t)
        _copy_linear_bias(src_k, dst_k, row_indices=kv_idx_t)
        _copy_linear_bias(src_v, dst_v, row_indices=kv_idx_t)
        _copy_linear_bias(src_o, dst_o, out_proj=P)

        # SwiGLU MLP projections (strictly synchronized gate, up, down)
        src_g, dst_g = teacher.get_mlp_gate(t_idx), student.get_mlp_gate(s_idx)
        src_u, dst_u = teacher.get_mlp_up(t_idx), student.get_mlp_up(s_idx)
        src_d, dst_d = teacher.get_mlp_down(t_idx), student.get_mlp_down(s_idx)

        wg_s = src_g.weight.data.to(device="cpu", dtype=torch.float64).index_select(0, mlp_idx_t) @ P
        wu_s = src_u.weight.data.to(device="cpu", dtype=torch.float64).index_select(0, mlp_idx_t) @ P
        wd_s = Pt @ src_d.weight.data.to(device="cpu", dtype=torch.float64).index_select(1, mlp_idx_t)

        dst_g.weight.data.copy_(wg_s.to(device=dst_g.weight.device, dtype=dst_g.weight.dtype))
        dst_u.weight.data.copy_(wu_s.to(device=dst_u.weight.device, dtype=dst_u.weight.dtype))
        dst_d.weight.data.copy_(wd_s.to(device=dst_d.weight.device, dtype=dst_d.weight.dtype))

        _copy_linear_bias(src_g, dst_g, row_indices=mlp_idx_t)
        _copy_linear_bias(src_u, dst_u, row_indices=mlp_idx_t)
        _copy_linear_bias(src_d, dst_d, out_proj=P)


def build_selection_matrix(
    teacher_dim: int, kept_indices: list[int]
) -> torch.Tensor:
    """Build an orthonormal binary selection matrix P (teacher_dim x len(kept_indices))."""
    P = torch.zeros((teacher_dim, len(kept_indices)), dtype=torch.float64)
    for col_i, row_i in enumerate(kept_indices):
        P[row_i, col_i] = 1.0
    return P


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
