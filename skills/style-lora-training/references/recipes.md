# Style LoRA training presets

Use the command in run_meta.json to check the actual training plan. These are initial settings for prepared datasets. Validate checkpoints against held-out originals, including subjects and compositions outside the training set. See [validation](validation.md).

## Anima

- Default mode `dit_only` freezes Qwen3 and trains DiT including its internal LLM adapter. Use `--no-train-llm-adapter` to isolate DiT blocks. Use `--mode style_dit_te` for a separate text encoder experiment (AdamW8bit TE LR 5e-6).
- Rank 64, alpha defaults to rank. AdamW8bit, LR 1.5e-4, batch 1, accumulation 2. The optional Prodigy path uses different LR defaults. Compare optimizers in separate runs.
- Shift 2.5, sigmoid scale 1.3, noise offset 0.07 via anima_entry.py. Verify compatibility with the configured trainer. With style focus, early blocks use a 0.72 LR multiplier, middle self-attention 0.85 and the internal adapter 0.60.
- The default epoch budget uses effective images per epoch from dataset_meta.json. Up to 180 uses 12 epochs, 181–320 uses 10 and larger sets use 8. Without metadata the launcher assumes 200. Check repeat counts and total steps before starting.
- Use `--no-shuffle` when freezing for cached text outputs. Live frozen text encoding via `--live-te-shuffle` permits shuffling.

## SDXL / Illustrious

- Default mode `unet_te` trains the UNet and text encoders. `--mode unet_only` freezes the text encoders and caches their outputs. Freeze with `--no-shuffle` when caching.
- Rank 32, alpha 16, AdamW8bit, UNet LR 1e-4, TE LR 2e-5, batch 1, accumulation 4, noise offset 0.03 and 8 epochs. The launcher supports AdamW8bit only for SDXL.
- Inspect the down, middle and up block multipliers in the prepared command. Compare against a run without style focus if pose control degrades.

## Selecting weights

Both presets save every two epochs by default. Compare checkpoints at matched sampler settings and prompts. Keep a base control, record trigger changes and use separate seeds for confirmation. Reject non-finite weights. Inspect effective rank, stage balance and peak norms alongside rendered results. Numerical warnings alone cannot establish style fidelity, leakage, composition control or a universal best epoch.
