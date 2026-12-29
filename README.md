# Anima LoRA Skills

[English](README.txt) · [简体中文](README.zh-CN.txt) · [日本語](README.ja-JP.txt)

[Style guide](skills/style-lora-training/references/usage.md) · [Character migration guide](skills/lora-cross-model-migration/references/usage.md) · [Changes](CHANGELOG.md)

Ready-to-use **Agent Skills** and reproducible cross-platform pipelines for **Anima (`anima-base-v1.0`)** and **SDXL / Illustrious / NoobAI** LoRA workflows.

Clone once, fill one `config.json`, and run directly in **Antigravity**, **Codex**, **Claude Code**, or as standalone CLI tools on **Windows / Linux / macOS**.

---

## Included Skills

| Skill | Purpose | Supported Architectures | Key Highlights |
| :--- | :--- | :--- | :--- |
| [**`style-lora-training`**](skills/style-lora-training/README.md) | Artist-agnostic **Style LoRA** training, SVD weight forensics, and 3-probe visual evaluation | **Anima Base 1.0**, **SDXL / Illustrious / NoobAI** | User-selected periods, reviewed variants, caption checks, prepare-only plans and evaluation against held-out works |
| [**`lora-cross-model-migration`**](skills/lora-cross-model-migration/README.md) | Distill existing **Character LoRAs** (single- or multi-outfit) from SDXL/Illustrious/Pony into Anima | **SDXL / Illustrious / Pony → Anima Base 1.0** | Configurable teacher prompting + no-artist `REF` consistency anchor + 3-layer prompting + Pure DiT `Prodigy` with `multires_noise`, a rank-32 baseline and independent checkpoint review, paired comparisons at a configurable strength (default `0.8`) |

Each skill under `skills/` is packaged separately (has its own `SKILL.md`, `README.md`, `agents/openai.yaml`, `config.example.json`, `scripts/`, and `references/`), while automatically inheriting the shared root `config.json` when installed from this repository.

---

## Quick Start (Download & Use)

### 1. Clone the repository

```bash
git clone https://github.com/rakkakiyuu/anima-lora-skills.git
cd anima-lora-skills
```

### 2. Run the 1-click installer

Codex honors `CODEX_HOME`. Force mode renames existing skills to sibling backups. Move backups out of the skill search path before restarting your agent. Preserve any private configuration separately.

The installer links both skills into your installed Agent skill directories (`~/.gemini/config/skills`, `~/.codex/skills`, `~/.claude/skills`) and creates a shared `config.json` from `config.example.json`.

**Windows (PowerShell — uses NTFS Junctions, no Admin required):**

```powershell
.\install.ps1
# Optional: target a specific agent or copy instead of link
# .\install.ps1 -Target antigravity -Mode link -Force
```

**Linux / macOS:**

```bash
chmod +x install.sh
./install.sh
# Optional: ./install.sh --target codex --mode link --force
```

### 3. Configure local paths (once for both skills)

Edit the generated `config.json` in the repository root and point it to your local ComfyUI, `sd-scripts`, WD14 tagger, and Python environments (all keys can also be supplied via `STYLE_LORA_*` or `MIGRATION_*` environment variables).

### 4. Verify your environment

```bash
# Style LoRA Training (Anima or SDXL)
python -B skills/style-lora-training/scripts/preflight.py --arch anima

# Character Cross-Model Migration
python -B skills/lora-cross-model-migration/scripts/preflight.py
```

Once preflight passes, invoke `$style-lora-training` or `$lora-cross-model-migration` directly from your coding agent, or run the scripts manually following each skill's `references/runbook.md`.

---

## Repository Structure

```text
anima-lora-skills/
├── README.md                              # Overview & 1-click install guide
├── LICENSE                                # MIT License
├── .gitignore / .gitattributes            # Clean ignores & unified LF line endings
├── config.example.json                    # Shared config template for both skills
├── install.ps1                            # Windows 1-click installer (Junction / Copy)
├── install.sh                             # Linux/macOS 1-click installer (Symlink / Copy)
└── skills/
    ├── style-lora-training/               # Style LoRA training & 3-probe eval skill
    │   ├── SKILL.md
    │   ├── README.md
    │   ├── agents/openai.yaml
    │   ├── config.example.json
    │   ├── references/
    │   └── scripts/
    └── lora-cross-model-migration/        # SDXL/ILL/Pony -> Anima character migration skill
        ├── SKILL.md
        ├── README.md
        ├── agents/openai.yaml
        ├── config.example.json
        ├── integrations/
        ├── references/
        └── scripts/
```

---

## Hardware & Software Prerequisites

Offline review and planning require Python 3.10+ and `python -m pip install -r requirements.txt` in a fresh virtual environment. The optional detector uses `skills/style-lora-training/requirements-ocr.txt` and a local DB ONNX file. Install GPU packages separately in the configured training environment following the chosen backend's requirements. Include safetensors and tokenizers. WD14 uses a separate runtime with Pillow, numpy and onnxruntime or onnxruntime-gpu. Preflight checks paths and module availability only. Check CUDA and backend compatibility separately. Models and third-party environments are external.

For training and rendering

- **GPU**: NVIDIA GPU with BF16 support (**8 GB VRAM minimum** with `--blocks_to_swap 16` + cached latents/TE outputs; 12–16 GB+ recommended for faster training).
- **ComfyUI**: Local installation with:
  - Anima models: `anima-base-v1.0.safetensors` (`models/diffusion_models/`), `qwen_3_06b_base.safetensors` (`models/text_encoders/`), `qwen_image_vae.safetensors` (`models/vae/`)
  - SDXL / Illustrious checkpoints (for SDXL style training or character teacher rendering)
- **Training backend**: [`kohya-ss/sd-scripts`](https://github.com/kohya-ss/sd-scripts) (Anima-capable branch) with PyTorch, `accelerate`, `diffusers`, `transformers`, `bitsandbytes`, and `prodigyopt`.
- **Offline WD14 tagger**: Local `SmilingWolf/wd-v1-4-convnext-tagger-v2` ONNX model (optional for style training, required for character migration).

---

## Safety & Design Principles

- **Zero hardcoded artist, character, or personal paths**: All local paths live in gitignored `config.json` or environment variables.
- **Prepare-only by default** (`style-lora-training`): `train.py` prints the exact plan and writes `run_meta.json` without touching the GPU unless `--execute` is passed.
- **Bounded visual inspection**: Contact sheets and evaluation grids are capped to ≤1200 px / ≤400 KB JPEGs by default.
- **Isolated ComfyUI evaluation**: Evaluation scripts spawn a clean temporary ComfyUI instance on a dedicated port and shut it down automatically after rendering.

---

## License

Released under the [MIT License](LICENSE).

## Workflow and upgrades

- Character migration requires a documented outfit target per group. Use the [checkpoint decision guide](skills/lora-cross-model-migration/references/training-parameters.md). Preview with `--plan-only`. An intermediate checkpoint and a shortened cosine run follow different schedules.
- Start with the [offline style curation guide](skills/style-lora-training/references/curation.md). Scope confirmation and a new reviewed freeze are required before execution. Legacy plans remain previewable. Style training uses [architecture-specific presets](skills/style-lora-training/references/recipes.md). Preview before using `--execute`. Bring your own prompts, held-out references and inference checkpoint for visual evaluation.
- Keep local configuration, personal training inputs, evaluation records and generated outputs outside the source tree.

## Validation standard v1.0

[Protocol and review schema](skills/lora-cross-model-migration/references/validation.md). Each skill carries a standalone copy. The migration teacher starts at 1.0 with a paired 0.8 probe. Deployment evaluation still defaults to 0.8. Check author guidance before rendering. Check [teacher admission and the training schedule](skills/lora-cross-model-migration/references/training-parameters.md) before preparing data. Both skills support `audit_review.py review.json` for evidence coverage.

## Offline review and compatibility

Run `python -B tests/test_cli.py` with Pillow and NumPy installed. Install PyTorch and safetensors for the optional CPU weight checks. No GPU or model downloads are needed. Migration uses one schedule for both preview and training. Preview with `--plan-only` before authorizing training. [Migration evidence guide](skills/lora-cross-model-migration/references/evidence.md) · [Style evaluation](skills/style-lora-training/SKILL.md#reference-based-evaluation).

New copy installs read the repository config via a local .shared-config path. Keep the repository available and update that file after moving it. Skill-local config overrides shared values. For an independent copy, set MIGRATION_CONFIG or STYLE_LORA_CONFIG explicitly. Existing installations are unchanged.

See [release notes](CHANGELOG.md) for optional migration checkpoint pauses and paired style review. Both require human visual assessment.
