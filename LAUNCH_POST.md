# Launch Post Draft (`weightshift` v0.3.0)

**Title:** I built `weightshift` — hybrid PCA residual rotation + activation-weighted GQA/SwiGLU slicing cut zero-shot PPL by ~400x vs. Uniform Weight Selection on `Qwen2.5-0.5B`

If you want to initialize a smaller LLM from a larger pretrained teacher, naive Uniform Weight Selection breaks representations badly. On the other hand, enterprise toolkits like NVIDIA ModelOpt are heavy to adopt for small single-GPU experiments.

So I built **`weightshift`**, a lightweight open-source PyTorch library that combines the best pieces of SliceGPT, Weight Subcloning, and Minitron into one clean `compress_init()` call:

- **Shared orthogonal PCA basis** on RMSNorm boundaries (keeps a standard Transformer with **zero** extra skip-connection matrices at inference)
- **Activation-weighted GQA KV-group + SwiGLU lockstep slicing** in the exact same single calibration pass
- **HF v5 hygiene built in:** unties shared `embed_tokens`/`lm_head`, projects Qwen2 `q/k/v` biases, and syncs strict `config.layer_types`
- **Optional LayerNorm folding** (`LayerNorm -> CenteredRMSNorm`) for GPT-2/ViT/BERT and **LoRA/PEFT** recovery in `distill_recover()`

**Real result on `Qwen/Qwen2.5-0.5B` (WikiText-2, single Colab T4):**
- Teacher (`Qwen2.5-0.5B`, 494.0M params): `2.9423` CE (**18.96 PPL**)
- Uniform Selection (`429.1M`, zero-shot): `11.5200` CE (**100,713.07 PPL**)
- Hybrid `weightshift` (`429.1M`, zero-shot): `5.5352` CE (**253.45 PPL**, `98.06%` PCA variance retained)
- Hybrid `weightshift` + 40 micro-steps KL+CE recovery: `4.7500` CE (**115.58 PPL**)

Install: `pip install weightshift` (`pip install "weightshift[hf,lora]"`)
Code (MIT licensed): https://github.com/PrajyotKore/weightshift

Feedback, benchmarks on Llama-3.2 / Qwen2.5-3B+, and PRs (especially ViT/GPT-2 adapter wrappers!) are very welcome.
