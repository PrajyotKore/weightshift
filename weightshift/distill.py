"""Lightweight recovery trainer supporting CE + teacher KL-divergence distillation and optional LoRA."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class DistillationConfig:
    """Hyperparameters for short post-compression recovery training."""

    steps: int = 100
    lr: float = 3e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    grad_clip: float = 1.0
    kl_alpha: float = 0.5
    temperature: float = 2.0
    eval_every: int = 25
    device: str | None = None
    # Optional LoRA / PEFT recovery to drastically cut AdamW VRAM on 3B-7B models.
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )

    def __post_init__(self) -> None:
        if not 0.0 <= self.kl_alpha <= 1.0:
            raise ValueError(f"kl_alpha must be in [0, 1], got {self.kl_alpha}")
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {self.temperature}")
        if self.steps <= 0:
            raise ValueError(f"steps must be positive, got {self.steps}")
        if self.use_lora and self.lora_r <= 0:
            raise ValueError(f"lora_r must be positive when use_lora=True, got {self.lora_r}")


@dataclass
class RecoveryReport:
    """Metrics recorded during recovery training."""

    zero_shot_loss: float
    final_eval_loss: float
    trainable_params: int = 0
    total_params: int = 0
    used_lora: bool = False
    history: list[dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _forward_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = model(x)
    return out.logits if hasattr(out, "logits") else out


def _lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return 1.0
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def wrap_with_lora(model: nn.Module, config: DistillationConfig) -> nn.Module:
    """Wrap a student model with PEFT LoRA adapters using lazy import."""
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise ImportError(
            "LoRA recovery requires optional dependency: pip install 'weightshift[lora]' (or pip install peft)"
        ) from exc

    lora_cfg = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.lora_target_modules),
        bias="none",
    )
    return get_peft_model(model, lora_cfg)


@torch.no_grad()
def evaluate_ce(
    model: nn.Module,
    eval_batches: Iterable[torch.Tensor],
    device: torch.device | None = None,
) -> float:
    """Evaluate average next-token cross-entropy loss."""
    was_training = model.training
    model.eval()
    target_device = device or next(model.parameters()).device
    losses: list[float] = []
    for batch in eval_batches:
        x = batch.to(target_device)
        logits = _forward_logits(model, x[:, :-1])
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1)
        )
        losses.append(float(loss.item()))
    if was_training:
        model.train()
    if not losses:
        raise ValueError("eval_batches yielded no batches")
    return sum(losses) / len(losses)


def distill_recover(
    student: nn.Module,
    train_batches: list[torch.Tensor],
    eval_batches: list[torch.Tensor],
    teacher: nn.Module | None = None,
    config: DistillationConfig | None = None,
) -> RecoveryReport:
    """Recover student performance with CE + optional teacher KL logit distillation.

    When ``config.use_lora`` is True, wraps the student with PEFT LoRA adapters,
    trains only low-rank parameters (dramatically lowering AdamW VRAM), and merges
    the adapters back into ``student`` upon completion.
    """
    cfg = config or DistillationConfig()
    if not train_batches:
        raise ValueError("train_batches cannot be empty")
    dev = torch.device(cfg.device) if cfg.device else next(student.parameters()).device

    active_model: nn.Module = student
    if cfg.use_lora:
        active_model = wrap_with_lora(student, cfg)

    active_model.to(dev)
    use_kl = teacher is not None and cfg.kl_alpha > 0.0
    if teacher is not None:
        teacher.to(dev)
        teacher.eval()

    trainable_list = [p for p in active_model.parameters() if p.requires_grad]
    trainable_params = sum(p.numel() for p in trainable_list)
    total_params = sum(p.numel() for p in active_model.parameters())

    zero_shot = evaluate_ce(active_model, eval_batches, device=dev)
    history: list[dict[str, float]] = [{"step": 0.0, "eval_ce": zero_shot}]

    opt = torch.optim.AdamW(
        trainable_list, lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    warmup_steps = int(round(cfg.steps * cfg.warmup_ratio))
    T = cfg.temperature

    active_model.train()
    for step in range(cfg.steps):
        mult = _lr_multiplier(step, cfg.steps, warmup_steps)
        for pg in opt.param_groups:
            pg["lr"] = cfg.lr * mult

        x = train_batches[step % len(train_batches)].to(dev)
        inp, tgt = x[:, :-1], x[:, 1:]

        s_logits = _forward_logits(active_model, inp)
        ce_loss = F.cross_entropy(s_logits.reshape(-1, s_logits.size(-1)), tgt.reshape(-1))

        if use_kl and teacher is not None:
            with torch.no_grad():
                t_logits = _forward_logits(teacher, inp)
            s_log_prob = F.log_softmax(s_logits / T, dim=-1)
            t_prob = F.softmax(t_logits / T, dim=-1)
            kl_loss = F.kl_div(s_log_prob, t_prob, reduction="batchmean") * (T * T) / inp.numel()
            loss = (1.0 - cfg.kl_alpha) * ce_loss + cfg.kl_alpha * kl_loss
        else:
            loss = ce_loss

        opt.zero_grad()
        loss.backward()
        if cfg.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(trainable_list, cfg.grad_clip)
        opt.step()

        if cfg.eval_every > 0 and (step + 1) % cfg.eval_every == 0:
            ev = evaluate_ce(active_model, eval_batches, device=dev)
            history.append({"step": float(step + 1), "eval_ce": ev})
            active_model.train()

    final_eval = evaluate_ce(active_model, eval_batches, device=dev)
    if history[-1]["step"] != float(cfg.steps):
        history.append({"step": float(cfg.steps), "eval_ce": final_eval})

    if cfg.use_lora and hasattr(active_model, "merge_and_unload"):
        active_model.merge_and_unload()

    return RecoveryReport(
        zero_shot_loss=zero_shot,
        final_eval_loss=final_eval,
        trainable_params=trainable_params,
        total_params=total_params,
        used_lora=cfg.use_lora,
        history=history,
    )
