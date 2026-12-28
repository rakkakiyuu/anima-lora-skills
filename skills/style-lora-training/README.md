# Style LoRA Training (Illustrious / SDXL & Anima)

An open-source **Agent Skill** and standalone cross-platform CLI pipeline for training clean, viewpoint-preserving **style LoRAs** on **Illustrious / NoobAI (SDXL)** and **Anima (`anima-base-v1.0`)**.

Works with **Codex**, **Antigravity**, **Claude Code**, or directly from the command line on Windows / Linux / macOS.

---

## Design Principles

Naive style LoRA training commonly suffers from three artist-agnostic failure modes:

1. **Viewpoint & Pose Collapse + Global Lighting Lock-In** — Because most real artist galleries contain <3% `from behind` views, unconstrained full-layer training overwrites early geometry/layout layers, while freezing the in-DiT `llm_adapter`, dropping `noise_offset` (upstream `anima_train_network.py` ignores it), or using low-sigma sampling locks global contrast and palette to Anima Base.
   - **Preset to evaluate**: Balanced block LR weighting (`--style-focus`, default ON: `blocks 0-8 @ 0.72×`, `mid self_attn @ 0.85×`, `llm_adapter @ 0.60×` on Anima DiT; `down/mid/up_lr_weight` on SDXL UNet), ComfyUI-native `train_llm_adapter=true` (keeping Qwen3 frozen & cached), real in-place Rectified-Flow `noise_offset = 0.07` via `anima_entry.py`, `dim=64/alpha=64`, and inference-aligned flow shifting (`shift=2.5, sigmoid_scale=1.3`).
2. **Painterly / Thick-Paint Drift** — Mixing low-BPP compressed 800px thumbnails into 1024px buckets with an undecayed `constant` learning rate smears fine lineart into soft painterly blobs.
   - **Preset to evaluate**: Pre-training **resolution + BPP (bits-per-pixel)** thumbnail auditing in `audit_dataset.py`, automatic native-resolution matching in `freeze_dataset.py`, and `cosine` + warmup scheduling.
3. **Clothing & Accessory Prior Leakage** — When an artist draws one motif heavily (e.g. a single outfit or accessory in >50% of images), strong text-encoder learning rates bind those items to the style trigger.
   - **Preset to evaluate**: Automatic high-frequency tag skew detection (`>= 50%`), **DiT + in-model LLM adapter by default on Anima** (optional ultra-gentle TE `5e-6`; gentle TE `2e-5` on SDXL), and optional generic subset balancing (`--balance-tag`).

---

## Repository Structure

```text
style-lora-training/
├── SKILL.md                  # Agent Skill entrypoint
├── README.md                 # Documentation
├── LICENSE                   # MIT License
├── config.example.json       # Portable path & model template (copy to config.json)
├── agents/openai.yaml        # Codex skill metadata
├── references/
│   ├── recipes.md            # Starting Anima & SDXL/Illustrious recipes
│   └── runbook.md            # Step-by-step commands (Step 0 ~ Step 5)
└── scripts/
    ├── config.py             # Unified config loader (config.json + STYLE_LORA_* env)
    ├── preflight.py          # Environment & model path verification
    ├── prepare_raw.py        # Quality-first multi-source dedup, BPP/monochrome screening & never-upscale norm
    ├── safe_sheets.py        # Self-contained 413-safe bounded JPEG contact-sheet generator
    ├── audit_dataset.py      # Resolution/BPP, real WD14 layout/text tags & prior-skew auditor
    ├── freeze_dataset.py     # BOM-free dataset.toml generator (single or balanced subsets)
    ├── anima_entry.py        # Tokenizer-aligned sd-scripts Anima trainer wrapper
    ├── train.py              # Unified Anima (DiT + adapter default) & SDXL trainer (prepare-only by default)
    ├── weights.py            # Per-stage (Early/Mid/Late) Frobenius norm & erank auditor
    ├── comfy_client.py       # Minimal stdlib-only ComfyUI HTTP client (SDXL & Anima)
    └── eval_style.py         # Lean 3-probe evaluator (front_style / from_behind / outfit_ood)
```

---

## Quick Start

### 1. Configure Local Paths

```bash
cp config.example.json config.json
```

Fill in `sd_scripts_dir`, `comfyui_dir` (for optional evaluation), `models_dir`, and Python executable paths, or pass them via `STYLE_LORA_*` environment variables (see `scripts/config.py`).

### 2. Run the Pipeline

```bash
# Step 0: Verify environment
python -B scripts/preflight.py --arch anima

# Step 1: Audit dataset quality, BPP compression risk, and tag skew
python -B scripts/audit_dataset.py /path/to/dataset --trigger my_style --out ./work/run1/audit.json

# Step 2: Freeze dataset.toml (auto-matches native resolution)
python -B scripts/freeze_dataset.py /path/to/dataset --out ./work/run1 --arch anima

# Step 3: Preview training plan (prepare-only), then add --execute when ready
python -B scripts/train.py ./work/run1 --arch anima --name my_style_anima_v1
python -B scripts/train.py ./work/run1 --arch anima --name my_style_anima_v1 --execute

# Step 4: Inspect layer-wise weight health & Early/Late separation
python -B scripts/weights.py ./work/run1/weights/my_style_anima_v1.safetensors

# Step 5: Run minimal 3-probe visual comparison (Base vs 0.7 vs 0.8)
python -B scripts/eval_style.py --arch anima --lora ./work/run1/weights/my_style_anima_v1.safetensors --trigger my_style --out ./work/run1/eval
```

---

## License

MIT License. See [LICENSE](LICENSE).

Use [reference-based evaluation](SKILL.md#reference-based-evaluation) for held-out comparisons and custom prompts. Block weighting, noise and sampler settings are candidates to validate separately on each target checkpoint.
