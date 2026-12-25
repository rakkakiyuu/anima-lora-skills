# Verified Style LoRA Recipes (Anima & Illustrious / SDXL)

All parameters below are verified directly against `kohya-ss/sd-scripts` (`networks.lora_anima` and `networks.lora`).

---

## 1. Anima Base 1.0 (`--arch anima`)

### Default Recipe: Style-Targeted DiT + In-DiT LLM Adapter (`--mode dit_only`, `--train-llm-adapter`)

Why DiT + in-DiT `llm_adapter` (with Qwen3 frozen & cached) is the default for Anima style LoRAs:
- **Frozen Qwen3 TE** preserves 100% of Anima's prompt obedience, `from behind` camera control, and zero outfit/accessory leakage, while keeping TE outputs cached (~5.6 GB VRAM at dim 64 on 8 GB GPUs).
- **In-DiT `train_llm_adapter=true` (`0.60×` LR)** unlocks the 6-layer text-to-DiT bridge inside Anima's diffusion model (100% natively loaded by ComfyUI `LoraLoader` via `lora_unet_llm_adapter_*`). Without it, frozen Qwen3 + frozen `llm_adapter` forces tags like `black hair` or `red skirt` to stay in Anima Base's default dark/high-sat palette, capping style faithfulness around ~60%.
- **Real Rectified-Flow `noise_offset = 0.07`** (activated via `scripts/anima_entry.py`'s in-place noise hook, since upstream `sd-scripts/anima_train_network.py` ignores `--noise_offset`) breaks the DC brightness shortcut so bright pastel, low-contrast, or ultra-dark styles shift global blacks/highlights cleanly without fighting Anima Base's native shadow contrast.
- **Inference-aligned flow shift (`shift=2.5, sigmoid_scale=1.3`)**: Anima inference uses `ModelSamplingAuraFlow(shift=3.0)`, where global lighting and palette are locked in `sigma ∈ [0.75, 0.96]`. `shift=2.5, sigmoid_scale=1.3` raises `sigma > 0.80` coverage 4.4× (from `8.2%` under plain `sigmoid` to `35.8%`, `p95=0.955`) while keeping `8.8%` `<0.30` fine-lineart coverage.
- **Full style capacity (`dim=64 / alpha=64`, `AdamW8bit 1.5e-4 cosine`, `grad_accum=2`)**: hits full working strength at `0.8` weight without extrapolation artifacts (note: `Prodigy + cosine` under-steps on <1,000-step Anima runs with `d ≈ 5.8e-5`).
- Pass `--no-train-llm-adapter --dim 32` for an ultra-compact (~87.6 MB) pure-DiT variant when a mild style overlay is preferred; pass `--mode style_dit_te` (gentle `te_lr=5e-6`) only if explicitly testing Qwen3 TE tuning.

| Parameter | Default | Rationale |
| --- | --- | --- |
| `network_module` | `networks.lora_anima` | Native Anima LoRA (`train_llm_adapter=true`, 340 modules, ~195 MB bf16) |
| `network_dim / alpha` | `64 / 64` | Full `1.0×` scale & capacity for lineart texture, eye/face geometry, and palette shifts at `0.8` weight |
| `optimizer_type` | `AdamW8bit` | Predictable convergence; avoid `Prodigy + cosine` under 1,000 steps |
| `learning_rate` (DiT mid/late style) | `1.5e-4` | Converges lineart, face proportions, and global lighting within `750–950` steps |
| `text_encoder_lr` (optional `--mode style_dit_te`) | Frozen (default) / `5e-6` if enabled | Zero Qwen3 language drift by default |
| `lr_scheduler` | `cosine` + 5% warmup | Smooth convergence; compare ep 6 / 8 / 10 / 12 via `weights.py` & visual probes |
| `network_reg_lrs` (`--style-focus`) | `blocks\.[0-8]\..*=<0.72×>,blocks\.(9\|1[0-5])\.self_attn\..*=<0.85×>,llm_adapter\..*=<0.60×>` | Allows silhouette, face proportions, and global tone to transform while protecting `from behind` & preventing adapter overfit (no commas inside regex!) |
| `timestep_sampling` | `shift`, `--discrete_flow_shift 2.5 --sigmoid_scale 1.3` | Matches Anima's `shift=3.0` inference curve (`35.8%` `sigma>0.80` global lighting + `8.8%` `sigma<0.30` fine lineart) |
| `noise_offset` | `0.07` (enforced via `anima_entry.py` in-place hook) | Breaks Rectified-Flow DC brightness lock-in while keeping `noisy_model_input` & `target = noise - latents` exact |
| `resolution` | Auto (`768` if median short side < 820 else `1024`) | Never blindly upscale 560–650px thumbnails into 1024px buckets |
| `bucket_reso_steps` | `16` | Required by WanVAE/Anima (`assert verify_bucket_reso_steps(16)`) |
| `epochs` | Auto (`<=180 -> 12`, `<=320 -> 10`, `>320 -> 8`, save every 2 ep) | ~750–950 steps (`grad_accum=2`); compare mid & final epochs |
| `grad_accum / batch` | `2 / 1` | Cleaner rank-1 style coherence than `grad_accum=1`; fits 8 GB VRAM (~5.6 GB) |
| `blocks_to_swap` | `16` (`dit_only`) / `20` (`--live-te-shuffle` or `style_dit_te`) | Tune downward on 16–24 GB GPUs for faster throughput |

### Alternative: Style-Targeted DiT + Ultra-Gentle Qwen3 TE (`--mode style_dit_te`)
- Enables Qwen3 TE LoRA at `te_lr = 5e-6` with live `shuffle_caption=true` and `caption_dropout_rate=0.05`.
- Use only when Pure DiT fails to bind a novel trigger cleanly; keep `Qwen3_TE` mean `||ΔW||_F <= 0.08` to avoid outfit prior bleed.

---

## 2. Illustrious / NoobAI / SDXL (`--arch sdxl`)

### Default Recipe: Style-Targeted Block-Weighted UNet + Gentle TE

Uses native `networks.lora` SDXL block LR weights (9 `down` blocks, 3 `mid` blocks, 9 `up` blocks):

| Parameter | Default | Rationale |
| --- | --- | --- |
| `network_module` | `networks.lora` | Standard SDXL LoRA |
| `network_dim / alpha` | `32 / 16` | Standard style rank |
| `unet_lr / text_encoder_lr` | `1e-4 / 2e-5` | Gentle TE preserves prompt controllability and reduces outfit lock-in |
| `lr_scheduler` | `cosine` + 5% warmup | Smooth convergence |
| `down_lr_weight` (`--style-focus`) | `0.2,0.2,0.2,0.2,0.3,0.3,0.5,0.6,0.7` | Suppresses early layout/pose encoder blocks (`IN00–IN08`) |
| `mid_lr_weight` (`--style-focus`) | `0.5,0.5,0.5` | Moderate bottleneck weight |
| `up_lr_weight` (`--style-focus`) | `0.8,0.9,1.0,1.0,1.0,1.0,0.9,0.8,0.7` | Focuses capacity on decoder style, lineart, and shading (`OUT00–OUT08`) |
| `min_snr_gamma` | `5` | Stabilizes high/low noise gradient balance |
| `noise_offset` | `0.03` | Prevents washed-out blacks/whites |
| `resolution` | Auto (`768` if median short side < 820 else `1024`) | Matches native dataset resolution |
| `bucket_reso_steps` | `64` | Standard SDXL bucket step |
| `epochs` | `8` (save every 1 ep) | Compare ep 6/7/8 |
| Low-VRAM option | `--mode unet_only` | Freezes CLIP TE1/TE2 and caches TE outputs (~8× faster on 8 GB GPUs) |

---

## 3. Weight Health Targets (`scripts/weights.py`)

| Check | Healthy Range | Warning Signal |
| --- | --- | --- |
| `NaN / Inf` | `0` | Any non-zero value → discard |
| Effective Rank (`erank`, `dim=32`) | `8 – 18` | `< 4` (collapsed) or `> 26` (noise) |
| Style Separation (`Early / Late` Frobenius ratio) | `< 0.70` (with `--style-focus`) | `>= 0.85` → layout/viewpoint hijack risk |
| Anima Late MLP peak `||ΔW||_F` | `0.35 – 0.80` | `> 0.90` → over-cooked / painterly drift risk (try earlier epoch or lower weight) |
| Qwen3 TE mean `||ΔW||_F` | `0.02 – 0.08` | `> 0.12` → trigger likely absorbing clothing/scene priors |
