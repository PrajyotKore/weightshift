"""Command-line interface for compressing Hugging Face CausalLM checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import torch

from weightshift import (
    CompressionConfig,
    TargetConfig,
    compress_init,
    verify_rotation_equivalence,
)
from weightshift.adapters import HFCausalLMAdapter


def _build_calib_batches(
    texts: Iterable[str],
    tokenizer,
    seq_len: int,
    batch_size: int,
    max_batches: int,
) -> list[torch.Tensor]:
    """Tokenize and pack text snippets into fixed-length causal LM batches."""
    token_ids: list[int] = []
    needed = max_batches * batch_size * seq_len
    for text in texts:
        text = text.strip()
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        token_ids.extend(ids)
        if len(token_ids) >= needed:
            break

    if len(token_ids) < seq_len:
        raise ValueError(
            f"Calibration text yielded only {len(token_ids)} tokens (< seq_len={seq_len})."
        )

    n_seqs = min(len(token_ids) // seq_len, max_batches * batch_size)
    usable = token_ids[: n_seqs * seq_len]
    tensor = torch.tensor(usable, dtype=torch.long).view(n_seqs, seq_len)
    return [tensor[i : i + batch_size] for i in range(0, n_seqs, batch_size) if i + batch_size <= n_seqs]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="weightshift-compress",
        description="Compress a Hugging Face Llama/Qwen2/Mistral model via hybrid weight transfer.",
    )
    p.add_argument("--model", required=True, help="HF model ID or local path (e.g. Qwen/Qwen2.5-0.5B)")
    p.add_argument("--output-dir", required=True, help="Directory to save student checkpoint & report")
    p.add_argument("--d-model", type=int, required=True, help="Target student hidden_size")
    p.add_argument("--n-heads", type=int, required=True, help="Target student num_attention_heads")
    p.add_argument("--n-kv-heads", type=int, required=True, help="Target student num_key_value_heads")
    p.add_argument("--intermediate-size", type=int, required=True, help="Target student MLP intermediate_size")
    p.add_argument("--num-layers", type=int, required=True, help="Target student num_hidden_layers")
    p.add_argument("--dataset", default="Salesforce/wikitext", help="HF dataset name for calibration")
    p.add_argument("--dataset-config", default="wikitext-2-raw-v1", help="HF dataset config name")
    p.add_argument("--text-column", default="text", help="Column name containing raw text")
    p.add_argument("--split", default="train", help="Dataset split to sample calibration data from")
    p.add_argument("--seq-len", type=int, default=256, help="Calibration sequence length")
    p.add_argument("--batch-size", type=int, default=4, help="Calibration batch size")
    p.add_argument("--max-batches", type=int, default=32, help="Number of calibration batches")
    p.add_argument("--residual-strategy", default="pca_slice", choices=["pca_slice", "uniform_select", "none"])
    p.add_argument("--mlp-strategy", default="act_magnitude", choices=["act_magnitude", "uniform_select", "none"])
    p.add_argument("--head-strategy", default="act_magnitude", choices=["act_magnitude", "uniform_select", "none"])
    p.add_argument("--depth-strategy", default="block_importance", choices=["block_importance", "uniform_select", "none"])
    p.add_argument("--verify-rotation", action="store_true", help="Run exact un-sliced rotation check before slicing")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "HF CLI requires optional deps: pip install transformers datasets accelerate safetensors"
        ) from exc

    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    torch_dtype = dtype_map[args.dtype]

    print(f"[weightshift] Loading teacher {args.model} ({args.dtype}) on {args.device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch_dtype)
    model.to(args.device)
    teacher = HFCausalLMAdapter(model)

    print(f"[weightshift] Loading calibration data {args.dataset}/{args.dataset_config}...")
    ds = load_dataset(args.dataset, args.dataset_config, split=args.split)
    calib_batches = _build_calib_batches(
        ds[args.text_column],
        tokenizer,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
    )

    if args.verify_rotation:
        print("[weightshift] Verifying exact orthogonal rotation invariance...")
        diff = verify_rotation_equivalence(
            teacher, calib_batches[0][:1, : min(32, args.seq_len)].to(args.device), atol=1e-2
        )
        print(f"[weightshift] Max logit |diff| before slicing: {diff:.3e}")

    target = TargetConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        intermediate_size=args.intermediate_size,
        num_layers=args.num_layers,
    )
    cfg = CompressionConfig(
        residual_strategy=args.residual_strategy,
        mlp_strategy=args.mlp_strategy,
        head_strategy=args.head_strategy,
        depth_strategy=args.depth_strategy,
        max_calibration_batches=args.max_batches,
        device=args.device,
    )

    print("[weightshift] Running hybrid weight-space compression...")
    student, report = compress_init(teacher, target, calib_batches, config=cfg)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    student.model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    report_path = report.save_json(out_dir / "compression_report.json")

    print(
        f"[weightshift] Saved student to {out_dir} "
        f"({report.teacher_params:,} -> {report.student_params:,} params, "
        f"ratio={report.compression_ratio:.2%})"
    )
    print(f"[weightshift] Report written to {report_path}")


if __name__ == "__main__":
    main()
