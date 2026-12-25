# LoRA Cross-Model Migration (SDXL / Illustrious / Pony → Anima)

An **Agent Skill** and reproducible cross-platform pipeline for distilling character LoRAs from **SDXL / Illustrious / Pony** into **Anima (`anima-base-v1.0`)** — achieving accurate multi-outfit restoration at strict **`0.8` inference weight** while remaining cleanly compatible with external Anima style LoRAs.

Works out of the box with **Antigravity**, **Codex**, **Claude Code**, or as a standalone CLI pipeline on **Windows / Linux / macOS**.

---

## Why This Pipeline?

Naive SDXL → Anima character LoRA distillation usually fails in one of two ways:
1. **Style hijack**: Rendering teacher datasets in a single art style causes Anima's DiT weights to memorize that style, overpowering external style LoRAs at inference time.
2. **Silhouette / outfit collapse**: Dropping `multires_noise` or relying only on coarse author triggers causes Anima's base priors to override complex or anti-prior outfits (especially at `0.8` weight).

This skill solves both with four empirically validated design choices:
- **24 Visually-Audited Danbooru Artists (`0.50` default weight) + Low-Variance Front/Back Turnaround Coverage + Targeted Top-Up** ([`references/danbooru_artists.json`](references/danbooru_artists.json)): Color-faithful, watermark-free, non-chibi artists evenly distributed across 18 large-subject turnaround slots per outfit (`6 full body` + `6 cowboy shot` + `6 upper body`, each split `3 front / 2 back / 1 side` → `9 front + 6 back + 3 side`; 89% alternating white/grey studio + 2 minimal soft-bokeh anchors; 4 clean buckets with 2 landscape sitting shots; zero headless/garment-invasive tags; explicit `distant, wide shot, small figure, head out of frame, cropped head` negative guard), paired with 1 no-artist reference image per group (`ref_requests.json`) pinned to Step 3 review sheets for strict low-variance curation — and `plan_dataset.py --topup` rerolls only shortfall slots (fresh seed + unused artist; `render.py` skips all valid slots) until every group stabilizes at target quota.
- **3-Layer Prompting**:
  - **Author Verbatim**: Preserves original published triggers unchanged (verifies against `.civitai.info` when present, or validates manual `author.json` groups when absent).
  - **Layer 1 (`groups.json`, inference & export)**: Author triggers + WD14-assisted, visually `REF`-verified incremental appearance/garment details (including disambiguating generic umbrella tags like `fake animal ears` → `cat ears`; `freeze_prodigy.py` blocks non-clothing/artist tags).
  - **Layer 2 (`.txt`, training only)**: Layer 1 + observed framing/pose/clean studio or soft-bokeh scene + that image's individual `artist_tag`.
- **Pure DiT + Prodigy + `multires_noise` + Under-Training Guard**: Trains only the **280 DiT modules** (`--network_train_unet_only`, no Qwen3 TE, no LLM Adapter to avoid cross-outfit color bleed) with `Prodigy (d_coef=2.0, cosine)`, `multires_noise (6, 0.3)`, and `noise_offset (0.03)`.
- **Dynamic Capacity & Per-Group Step Scaling**: `1–5` outfits → `dim=32, alpha=16`, `6+` outfits → `dim=48, alpha=24`; `1` outfit → `20 ep` (≥280 steps/g), `2–5` outfits → `14 ep` (≥210 steps/g), `6+` outfits → `16 ep` (≥240 steps/g); `weights.py` checks `eff2_per_group >= 1.0` & `max_up <= 0.035`, verified at strict `0.8` weight with unseen seeds + OOD bookstore scenes.

---

## Supported Migration Modes

| Mode | Best For | Key Adjustment |
| :--- | :--- | :--- |
| **Standard Fixed-Outfit** *(default)* | Single or multi-outfit character LoRAs (1–11+ outfits) | 24-artist pool + Layer 1 garment details + Pure DiT Prodigy |
| **Identity-Only (Outfit-Free)** | Single-trigger characters or `Appearance` base groups | Varied non-repeating outfits on teacher images; **invert tagging** via `row_extras` (zero outfits in Layer 1, full temporary outfit tags in Layer 2 `.txt`) |
| **Style-Preserving / Dual-Track Switch** | Anime-screencap or strong native-style source LoRAs | 50/50 Track A (native style + style tag) vs Track B (24-artist pool + `row_omit` on style tag + `allow_custom_weight`) — see [`references/runbook.md`](references/runbook.md) |

---

## Repository Structure

```text
lora-cross-model-migration/
├── SKILL.md                        # Agent Skill entrypoint (Antigravity / Codex / Claude Code)
├── README.md                       # Project documentation
├── LICENSE                         # MIT License
├── .gitattributes                  # Unified LF line endings
├── config.example.json             # Local paths & model filenames template (copy to config.json)
├── references/
│   ├── danbooru_artists.json       # 24 visually-audited Danbooru artists
│   └── runbook.md                  # End-to-end step-by-step runbook (Step 0 ~ Step 7 + modes)
├── scripts/
│   ├── config.py                   # Unified config loader (config.json + MIGRATION_* env vars)
│   ├── comfy_client.py             # Stdlib-only proxy-safe ComfyUI HTTP client & SDXL/Anima graph builder
│   ├── preflight.py                # Environment, package & model path verification
│   ├── lab.py                      # Stdlib-only source LoRA header / metadata inspector
│   ├── groups.py                   # Author trigger group verifier (with & without .civitai.info)
│   ├── plan_dataset.py             # Multi-artist, multi-framing, 70/30 neutral scene planner
│   ├── render.py                   # Isolated temporary ComfyUI batch renderer (SHA-256 resume)
│   ├── sheet.py                    # Contact sheet builder for visual curation
│   ├── wd14_tags.py                # Offline WD14 consensus missing-tag detector
│   ├── freeze_prodigy.py           # 3-layer dataset & dataset.toml freezer (supports row_extras / row_omit)
│   ├── conditioning.py             # Optional Anima prompt-prefix wrapper
│   ├── entry.py                    # Tokenizer-aligned sd-scripts Anima trainer wrapper
│   ├── train.py                    # Cross-platform Pure DiT + Prodigy training launcher
│   ├── train.ps1                   # Windows PowerShell wrapper around train.py
│   ├── weights.py                  # Safetensors structural & Frobenius-norm energy auditor
│   ├── eval_simple.py              # Strict 0.8-weight Teacher vs Anima & OOD evaluator
│   └── export_bundle.py            # Generic verified bundle exporter (weight + triggers + preview)
└── integrations/
    └── sd_studio_install.py        # Optional SD Studio library installer
```

---

## Prerequisites

- **GPU**: NVIDIA GPU with BF16 support (16 GB+ VRAM recommended with `--blocks_to_swap 16`).
- **ComfyUI**: Local installation with:
  - Teacher SDXL / Illustrious checkpoint (default: `WAI-Nsfw-Illustrious-17.safetensors` under `models/checkpoints/`)
  - Anima models: `anima-base-v1.0.safetensors` (`models/diffusion_models/`), `qwen_3_06b_base.safetensors` (`models/text_encoders/`), `qwen_image_vae.safetensors` (`models/vae/`)
- **Training environment (`python_train`)**: [`kohya-ss/sd-scripts`](https://github.com/kohya-ss/sd-scripts) (Anima-capable branch) with `torch`, `accelerate`, `diffusers`, `transformers`, and `prodigyopt`.
- **Utility & tagging environment (`python_venv`)**: `Pillow`, `numpy`, and `onnxruntime` (or `onnxruntime-gpu`).
- **Offline WD14**: Local `SmilingWolf/wd-v1-4-convnext-tagger-v2` ONNX model directory for `wd14_tags.py`.

---

## Quick Start

### 1. Install as an Agent Skill

Clone into your agent's skills directory:

```bash
# Antigravity
git clone https://github.com/rakkakiyuu/lora-cross-model-migration.git ~/.gemini/config/skills/lora-cross-model-migration

# Codex
git clone https://github.com/rakkakiyuu/lora-cross-model-migration.git ~/.codex/skills/lora-cross-model-migration

# Claude Code
git clone https://github.com/rakkakiyuu/lora-cross-model-migration.git ~/.claude/skills/lora-cross-model-migration
```

### 2. Configure Local Paths

Copy `config.example.json` to `config.json` (gitignored) and fill in your local ComfyUI, `sd-scripts`, WD14, and Python paths:

```bash
cp config.example.json config.json
```

Alternatively, every key can be provided purely via `MIGRATION_*` environment variables without a `config.json` (see [`scripts/config.py`](scripts/config.py)). Unset optional fields (`models_dir`, `python_train`, `comfyui_python`) automatically derive sensible defaults.

### 3. Verify Environment

```bash
python -B scripts/preflight.py
```

Once `preflight OK` appears, either ask your coding agent to migrate a character LoRA using this skill, or follow [`references/runbook.md`](references/runbook.md) step by step.

---

## License

Released under the [MIT License](LICENSE).
