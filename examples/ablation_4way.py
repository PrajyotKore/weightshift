"""Rigorous 4-way ablation benchmark with seq_len=512, tokens/sec, and peak VRAM.

Compares:
  1. Uniform Selection (data-free baseline)
  2. Pure PCA Residual Slicing (no MLP/head/depth pruning)
  3. Pure Activation-Weighted MLP/Head/Depth Pruning (no residual PCA slicing)
  4. Full Hybrid weightshift (PCA residual + activation-weighted MLP/head/depth)

Run on a GPU:
    python examples/ablation_4way.py --model Qwen/Qwen2.5-1.5B
"""

from __future__ import annotations

import argparse
import gc
import math
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from weightshift import CompressionConfig, TargetConfig, compress_init, evaluate_ce
from weightshift.adapters import HFCausalLMAdapter
from weightshift.cli import _build_calib_batches


@torch.no_grad()
def measure_throughput_and_vram(
    model: torch.nn.Module, sample_ids: torch.Tensor, device: str, iters: int = 10
) -> tuple[float, float]:
    """Measure forward-pass tokens/sec and peak allocated VRAM (MB)."""
    model.eval()
    x = sample_ids.to(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    # Warmup
    for _ in range(2):
        _ = model(x)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(x)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    tps = (x.numel() * iters) / max(elapsed, 1e-6)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return tps, peak_mb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--calib-batches", type=int, default=16)
    parser.add_argument("--eval-batches", type=int, default=16)
    args = parser.parse_args()

    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    teacher_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    teacher = HFCausalLMAdapter(teacher_model)

    ds_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ds_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    calib = _build_calib_batches(ds_train["text"], tokenizer, seq_len=args.seq_len, batch_size=1, max_batches=args.calib_batches)
    eval_b = _build_calib_batches(ds_val["text"], tokenizer, seq_len=args.seq_len, batch_size=1, max_batches=args.eval_batches)

    t_ce = evaluate_ce(teacher.model, eval_b, device=torch.device(device))
    t_tps, t_mb = measure_throughput_and_vram(teacher.model, eval_b[0], device)
    print(f"| **Teacher (`{args.model}`)** | {sum(p.numel() for p in teacher.model.parameters())/1e9:.2f}B | **{math.exp(t_ce):.2f}** | {t_tps:,.0f} tok/s | {t_mb:,.0f} MB |")

    # Shared compressed targets
    kv = teacher.n_kv_heads
    raw_h = max(kv, int(teacher.n_heads * 0.75))
    h_s = max(kv, (raw_h // kv) * kv)
    if h_s == teacher.n_heads and teacher.n_heads >= 2 * kv:
        h_s = teacher.n_heads - kv
    d_s = h_s * teacher.head_dim
    mlp_s = max(64, int(round(teacher.intermediate_size * 0.70 / 64) * 64))
    l_s = max(1, int(round(teacher.num_layers * 0.80)))

    variants = [
        (
            "Uniform Selection",
            TargetConfig(d_model=d_s, n_heads=h_s, n_kv_heads=kv, intermediate_size=mlp_s, num_layers=l_s),
            CompressionConfig(residual_strategy="uniform_select", mlp_strategy="uniform_select", head_strategy="uniform_select", depth_strategy="uniform_select", device=device),
            None,
        ),
        (
            "Pure PCA Residual (no MLP/depth)",
            TargetConfig(d_model=d_s, n_heads=h_s, n_kv_heads=kv, intermediate_size=teacher.intermediate_size, num_layers=teacher.num_layers),
            CompressionConfig(residual_strategy="pca_slice", mlp_strategy="none", head_strategy="act_magnitude", depth_strategy="none", max_calibration_batches=args.calib_batches, device=device),
            calib,
        ),
        (
            "Pure MLP/Depth Prune (no PCA)",
            TargetConfig(d_model=teacher.d_model, n_heads=teacher.n_heads, n_kv_heads=kv, intermediate_size=mlp_s, num_layers=l_s),
            CompressionConfig(residual_strategy="none", mlp_strategy="act_magnitude", head_strategy="none", depth_strategy="block_importance", max_calibration_batches=args.calib_batches, device=device),
            calib,
        ),
        (
            "Full Hybrid weightshift",
            TargetConfig(d_model=d_s, n_heads=h_s, n_kv_heads=kv, intermediate_size=mlp_s, num_layers=l_s),
            CompressionConfig(residual_strategy="pca_slice", mlp_strategy="act_magnitude", head_strategy="act_magnitude", depth_strategy="block_importance", max_calibration_batches=args.calib_batches, device=device),
            calib,
        ),
    ]

    for name, tgt, cfg, loader in variants:
        student, rep = compress_init(teacher, tgt, loader, config=cfg)
        student.model.to(device=device, dtype=dtype)
        ce = evaluate_ce(student.model, eval_b, device=torch.device(device))
        tps, mb = measure_throughput_and_vram(student.model, eval_b[0], device)
        print(
            f"| {name} | {rep.student_params/1e9:.2f}B ({rep.compression_ratio:.1%}) "
            f"| {math.exp(min(ce, 20)):,.2f} | {tps:,.0f} tok/s | {mb:,.0f} MB |"
        )
        del student
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
