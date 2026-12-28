# Launch Post Draft (`weightshift` v0.3.1)

**Title:** I built `weightshift` and ran a 4-way ablation on `Qwen2.5-1.5B` — here is what actually preserves zero-shot quality

If you want to initialize a smaller LLM from a larger pretrained teacher, naive Uniform Weight Selection breaks representations badly. So I built **`weightshift`** (`pip install weightshift`), a lightweight open-source PyTorch library that unifies task-calibrated PCA residual projection, activation-weighted GQA/SwiGLU slicing, and block-importance depth pruning in one `compress_init()` call.

**I ran a 4-way ablation on `Qwen/Qwen2.5-1.5B` (`seq_len=512`, WikiText-2):**
- **Teacher (`Qwen/Qwen2.5-1.5B`, 1.54B):** `9.20` PPL | `12,386 tok/s`
- **Uniform Selection (`0.79B`, 51.4%):** `326,215.18` PPL | `18,898 tok/s`
- **Pure PCA Residual (`1.16B`, 74.8%):** `1,330.57` PPL | `14,984 tok/s`
- **Pure MLP/Depth Prune (`1.22B`, 79.3%):** **`57.11` PPL** | **`18,127 tok/s`** (`1.46×` faster)
- **Full Hybrid `weightshift` (`0.79B`, 51.4%):** `2,833.36` PPL | **`18,532 tok/s`** (`1.50×` faster)

**The honest takeaway:** Keeping `d_model` intact and pruning MLP + depth beat global PCA residual slicing by **~23× in zero-shot perplexity** at roughly the same size (`1.22B` vs `1.16B`). Most of the zero-shot damage in Full Hybrid comes from forcing every layer through one shared residual basis `Q`. On `SmolLM2-1.7B` (width-preserving, 69.7% params kept), that kept zero-shot PPL at **114.68** (teacher `12.02`) vs `529,499.50` for Uniform Selection.

Install: `pip install weightshift`
Repo (MIT): https://github.com/PrajyotKore/weightshift

Next up: per-layer orthogonal rotations (`Q_l`) to close the residual-slicing gap, standalone VRAM profiling, and LoRA recovery benchmarks at convergence. Feedback and PRs welcome!
