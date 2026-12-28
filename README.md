<p align="center">
  <img src="assets/logo.png" alt="weightshift logo" width="220" />
</p>

# weightshift

[[https://img.shields.io/pypi/v/weightshift]](https://pypi.org/project/weightshift/)
[![CI](https://github.com/PrajyotKore/weightshift/actions/workflows/ci.yml/badge.svg)](https://github.com/PrajyotKore/weightshift/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

A lightweight PyTorch library for **task-conditioned hybrid weight-transfer initialization**. Given a pretrained Transformer teacher, a small calibration set from task X, and a smaller student config, `weightshift` builds a smaller, structurally valid student checkpoint ready for fast recovery fine-tuning.

## Verified Results (WikiText-2, Zero-Shot on Single Colab GPU)

| Model | Params | Ratio | Uniform Selection PPL | Hybrid `weightshift` PPL | PCA Var | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Qwen/Qwen2.5-0.5B`** (T4) | 494M → 429M | 86.85% | 100,713.07 | **253.45** | 0.9806 | Teacher: 18.96; **115.58** after 40 KL+CE steps |
| **`Qwen/Qwen2.5-1.5B`** (T4) | 1.54B → 793M | 51.36% | 250,117.85 | **2,792.16** | 0.9574 | ~90× lower zero-shot PPL |
| **`Qwen/Qwen2.5-3B`** (L4) | 3.09B → 1.65B | 53.56% | 18,988.00 | **1,614.40** | 0.9705 | ~12× lower zero-shot PPL |
| **`TinyLlama-1.1B-Chat-v1.0`** | 1.10B → 0.53B | 47.87% | 24,003.08 | **2,900.55** | 0.9504 | Teacher: 11.26 (~8× lower PPL) |
| **`HuggingFaceTB/SmolLM2-1.7B`** | 1.71B → 1.19B | 69.69% | 529,499.50 | **114.68** | 1.0000 | Teacher: 12.02 (MLP + depth compression, **~4,617×** lower PPL) |

Run across models with `pip install "weightshift[hf,lora]"`.

## How It Works

`weightshift` applies each compression technique only where it is mathematically sound:

- **Residual stream (norm boundaries):** Folds learned RMSNorm scales into adjacent linear projections (plus exact `LayerNorm → CenteredRMSNorm` folding for GPT-2/ViT/BERT), computes a float64 task-calibrated PCA basis `Q`, and projects embeddings, `W_in`, `W_out`, and `lm_head` consistently using a shared orthogonal basis—**zero extra skip-connection matrices** at inference.
- **Attention & SwiGLU MLP interiors:** Scores KV head groups (preserving Grouped-Query Attention alignment) and SwiGLU intermediate neurons by L2 calibration activation energy, slicing `W_gate`, `W_up`, and `W_down` in lockstep (with optional Qwen2 `q/k/v` bias slicing).
- **Depth reduction:** Scores Transformer blocks by mean cosine distance `1 - cos(in, out)` and keeps the highest-impact layers.
- **Low-memory recovery:** Built-in `distill_recover()` supports cross-entropy + temperature-scaled KL logit distillation and optional **LoRA/PEFT** (`use_lora=True`) to recover 3B–7B models on a single GPU.

## Installation

```bash
# Core (PyTorch only)
pip install weightshift

# With Hugging Face CausalLM CLI + optional LoRA recovery
pip install "weightshift[hf,lora]"
```

## Quickstart

```python
import torch
from transformers import AutoModelForCausalLM
from weightshift import CompressionConfig, DistillationConfig, TargetConfig, compress_init, distill_recover
from weightshift.adapters import HFCausalLMAdapter

teacher = HFCausalLMAdapter(AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16))
target = TargetConfig(d_model=768, n_heads=12, n_kv_heads=2, intermediate_size=3648, num_layers=20)

student, report = compress_init(teacher, target, calibration_loader=calib_batches)
report.save_json("compression_report.json")

# Recover with CE + KL distillation (or set use_lora=True to save VRAM)
rec_report = distill_recover(
    student.model,
    train_batches=calib_batches,
    eval_batches=eval_batches,
    teacher=teacher.model,
    config=DistillationConfig(steps=40, lr=2e-5, kl_alpha=0.5, temperature=2.0),
)
```

Or from the CLI:

```bash
weightshift-compress \
  --model Qwen/Qwen2.5-0.5B \
  --output-dir ./qwen25_student \
  --d-model 768 --n-heads 12 --n-kv-heads 2 \
  --intermediate-size 3648 --num-layers 20 \
  --verify-rotation
```

## License

MIT — see [LICENSE](LICENSE).
