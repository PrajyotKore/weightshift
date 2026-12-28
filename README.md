<p align="center">
  <img src="assets/logo.png" alt="weightshift logo" width="140" />
</p>

# weightshift

<p>
  <a href="https://github.com/PrajyotKore/weightshift/actions/workflows/ci.yml"><img src="https://github.com/PrajyotKore/weightshift/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://pypi.org/project/weightshift/"><img src="https://img.shields.io/pypi/v/weightshift.svg" alt="PyPI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10+-blue.svg" alt="Python 3.10+" /></a>
</p>



A lightweight PyTorch library for **task-conditioned hybrid weight-transfer initialization**. Given a pretrained Transformer teacher, a small calibration set from task X, and a smaller student config, `weightshift` builds a smaller, structurally valid student checkpoint ready for fast recovery fine-tuning.

## Verified Results (WikiText-2, Single Colab GPU)

### Width-Compressed (GQA Models — Residual PCA + GQA/SwiGLU + Depth)

| Teacher Model | Params (Teacher → Student) | Size Kept | Uniform Selection Zero-Shot PPL | Hybrid `weightshift` Zero-Shot PPL | Residual PCA Var | Teacher PPL / Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Qwen/Qwen2.5-0.5B`** | `494.0M → 429.1M` | 86.85% | 100,713.07 | **253.45** | 0.9806 | Teacher: `18.96` · **115.58** after 40 KL+CE steps |
| **`Qwen/Qwen2.5-1.5B`** | `1.54B → 792.8M` | 51.36% | 250,117.85 | **2,792.16** | 0.9574 | ~90× lower PPL than Uniform |
| **`Qwen/Qwen2.5-3B`** | `3.09B → 1.65B` | 53.56% | 18,988.00 | **1,614.40** | 0.9705 | L4 `bf16` · ~12× lower PPL than Uniform |
| **`TinyLlama/TinyLlama-1.1B-Chat-v1.0`** | `1.10B → 0.53B` | 47.87% | 24,003.08 | **2,900.55** | 0.9504 | Teacher: `11.26` · ~8× lower PPL than Uniform |

### Width-Preserving (MHA Model — MLP + Depth Only)

| Teacher Model | Params (Teacher → Student) | Size Kept | Uniform Selection Zero-Shot PPL | Hybrid `weightshift` Zero-Shot PPL | Residual PCA Var | Teacher PPL / Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`HuggingFaceTB/SmolLM2-1.7B`** | `1.71B → 1.19B` | 69.69% | 529,499.50 | **114.68** | 1.0000 | Teacher: `12.02` · Full `d_model` kept (`n_heads == n_kv_heads`); 30% MLP + 20% depth pruned |

## 4-Way Ablation (`Qwen/Qwen2.5-1.5B`, `seq_len=512`, `v0.3.1`)

Run with `python examples/ablation_4way.py --model Qwen/Qwen2.5-1.5B --seq-len 512`:

| Variant | Student Params | Zero-Shot PPL | Throughput | Peak VRAM\* |
| :--- | :---: | :---: | :---: | :---: |
| **Teacher (`Qwen/Qwen2.5-1.5B`)** | 1.54B | **9.20** | 12,386 tok/s | 3,118 MB |
| Uniform Selection | 0.79B (51.4%) | 326,215.18 | 18,898 tok/s | 4,627 MB\* |
| Pure PCA Residual (no MLP/depth) | 1.16B (74.8%) | 1,330.57 | 14,984 tok/s | 5,332 MB\* |
| Pure MLP/Depth Prune (no PCA) | 1.22B (79.3%) | **57.11** | **18,127 tok/s** (1.46×) | 5,461 MB\* |
| Full Hybrid `weightshift` | 0.79B (51.4%) | 2,833.36 | **18,532 tok/s** (1.50×) | 4,627 MB\* |

*\*Peak VRAM note: in `v0.3.1`, the teacher remained resident on GPU while measuring student forward passes, so student peak VRAM reflects `teacher + student` footprint rather than standalone student VRAM.*

**Key finding:** Pure MLP/Depth pruning (`57.11` PPL, `1.46×` faster) outperforms Pure PCA Residual slicing (`1,330.57` PPL, `1.21×` faster) by **~23× in zero-shot perplexity** at a similar parameter count (`1.22B` vs `1.16B`). Most of the zero-shot degradation in Full Hybrid comes from projecting through a single shared global residual basis `Q`. If you want the strongest zero-shot starting point before distillation, keep `d_model` intact (`residual_strategy="none"`) and prune MLP + depth first.

## How It Works

`weightshift` applies each compression technique only where it is mathematically sound:

- **Residual stream (norm boundaries):** Folds learned RMSNorm scales into adjacent linear projections, computes per-layer trace-normalized residual covariances (preventing high-magnitude late layers from dominating `Q`), and projects embeddings, `W_in`, `W_out`, and `lm_head` consistently using a shared orthogonal basis—**zero extra skip-connection matrices** at inference. Includes a RoPE-safe `head_dim` guard (raises unless `allow_head_dim_slice=True`, in which case split-half RoPE pairs are sliced symmetrically).
- **Attention & SwiGLU MLP interiors:** Scores KV head groups (preserving Grouped-Query Attention alignment) and SwiGLU intermediate neurons by L2 calibration activation energy, slicing `W_gate`, `W_up`, and `W_down` in lockstep (with optional Qwen2 `q/k/v` bias slicing).
- **Depth reduction:** Scores Transformer blocks by mean cosine distance `1 - cos(in, out)` and keeps the highest-impact layers.
- **Low-memory recovery:** Built-in `distill_recover()` supports cross-entropy + temperature-scaled KL logit distillation and optional **LoRA/PEFT** (`use_lora=True`) to recover 3B–7B models on a single GPU.
- **Exact `LayerNorm → CenteredRMSNorm` helper:** Included in `weightshift/layernorm.py` as a verified building block for future non-RMSNorm adapters.

## Current Scope & Limitations

- **Supported architectures:** `HFCausalLMAdapter` currently targets Llama, Qwen2, and Mistral-style CausalLM models. Dedicated GPT-2, ViT, and BERT adapters are not yet included.
- **Shared global residual basis:** Projecting every layer with one global `Q` loses substantially more zero-shot quality than MLP/depth pruning alone (see ablation above). Per-layer rotations (`Q_l`) are planned.
- **Tied embeddings:** When a teacher ties `embed_tokens` and `lm_head`, `weightshift` unties them and logs the exact extra `lm_head` parameter count in `CompressionReport.warnings`.

## Installation

```bash
# Core (PyTorch only)
pip install weightshift

# With Hugging Face CausalLM CLI + optional LoRA recovery
pip install "weightshift[hf,lora]"

# Or install the latest from GitHub
pip install "weightshift[hf,lora] @ git+[https://github.com/PrajyotKore/weightshift.git](https://github.com/PrajyotKore/weightshift.git)"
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
