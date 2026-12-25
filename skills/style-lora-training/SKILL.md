---
name: style-lora-training
description: 通用画风 LoRA 训练与验收流水线（支持 Illustrious/NoobAI SDXL 与 Anima Base 1.0）：数据画质与高频先验审计、防构图劫持的分层限权与时间步偏置训练（默认仅生成计划，需显式授权才开训）、逐段权重 SVD 体检，以及精简 3 探针验收（正面画风还原、背面机位存活、换装 OOD 先验检查）。只读咨询或预读时不启动训练或推理进程。
metadata:
  short-description: General-purpose SDXL/Illustrious & Anima style LoRA training and 3-probe evaluation
---

# Style LoRA Training (Illustrious / SDXL & Anima)

An open-source, artist-agnostic pipeline for training **style LoRAs** on **Illustrious / NoobAI (SDXL)** and **Anima (`anima-base-v1.0`)** without per-artist hacks.

It targets three universal failure modes of naive style LoRA runs:
1. **Viewpoint & pose collapse + global lighting lock-in** — solved via **balanced block LR weighting** (`blocks 0-8 @ 0.72×`, `mid self_attn @ 0.85×`, `llm_adapter @ 0.60×` on Anima; `down/mid/up` weighting on SDXL), **inference-aligned flow shifting** (`shift=2.5, sigmoid_scale=1.3`), and **real Rectified-Flow `noise_offset = 0.07`** (activated via `scripts/anima_entry.py` in-place hook).
2. **Texture / impasto drift & bubble/watermark leakage** — solved via **pre-training quality & BPP compression auditing** (catching low-BPP compressed thumbnails before upscaling them into 1024px buckets), `cosine` + warmup scheduling, and text/bubble/censor exposure reporting.
3. **Clothing / accessory prior hijacking** — solved via **universal high-frequency tag auditing** (flagging any non-trigger tag ≥50% share), **Pure DiT by default on Anima** (zero Qwen3 TE prior drift; optional ultra-gentle TE `5e-6`), gentle TE on SDXL (`2e-5`), and optional **subset frequency balancing**.

> **Dataset curation happens upstream.** Clean raw dumps first (e.g. with `lora-dataset-curation`); this skill audits a prepared dataset, freezes `dataset.toml`, trains, audits weights, and runs the minimal 3-probe evaluation.

## Hard Rules

- **No artist-specific hardcoding**: never bake artist-specific clothing or subject rules into scripts or recipes; use generic frequency audits and balancing knobs.
- **Prepare-only by default**: `scripts/train.py` prints the resolved plan and writes `dataset.toml` + `run_meta.json`, and refuses to start training unless `--execute` is explicitly passed after user approval.
- **GPU exclusivity**: confirm no other training or ComfyUI process is holding VRAM before launching `--execute` or `eval_style.py`.
- **Bounded visual review**: all evaluation sheets are saved as bounded JPEGs (≤1200 px, ≤400 KB) to prevent context payload bloat (`413`).
- **Portable configuration**: all paths live in `config.json` (gitignored, copied from `config.example.json`) or `STYLE_LORA_*` environment variables.

## Workflow (Step 0 ~ Step 5)

Full commands and parameter tables live in [references/runbook.md](references/runbook.md); verified SDXL & Anima recipes live in [references/recipes.md](references/recipes.md).

- **Step 0 — Preflight**: `python -B scripts/preflight.py --arch <anima|sdxl>` to verify Python, `sd-scripts`, and base model paths.
- **Step 1 — Quality-First Raw Prep & Audit**:
  - *(Optional, when starting from raw multi-source dumps)* `python -B scripts/prepare_raw.py --source pixiv=/path/a --source fanbox=/path/b --out <dataset_dir>`: ranks highest-resolution lossless originals FIRST before `dHash<=4` dedup (so HD copies automatically supersede 50KB compressed thumbnails), drops monochrome & `<768px` low-BPP thumbnails, never upscales (only downscales `>1280px` → `1280px`), and flags `dHash 5..8` near-diffs in `_source_map.tsv`.
  - Tag captions (if untagged; pass `WD14_FORCE_CPU=1` + `PYTHONPATH=<sd_scripts_dir>` to run WD14 on CPU without interrupting GPU jobs; write UTF-8 without BOM with trigger first).
  - Audit: `python -B scripts/audit_dataset.py <dataset_dir> --trigger <trigger> --out <run_dir>/audit.json`.
  - Review via bounded 413-safe contact sheets (`python -B scripts/safe_sheets.py --source <dataset_dir> --out <run_dir>/sheets`, max 6 sheets read per turn) in two passes: quarantine multi-panel manga grids, FANBOX/promo ad cards, covers/menus, rough doodles, and redundant multi-page expression/bubble diffs (always keeping the single cleanest, lowest-text copy).
- **Step 2 — Freeze Dataset Config**: `python -B scripts/freeze_dataset.py <dataset_dir> --out <run_dir> --arch <anima|sdxl>` (pass `--no-shuffle` for default Anima cached-TE Pure DiT; supports optional `--balance-tag` subset balancing, `--promote-censor-tags` to lift `censored` / `bar censor` / `mosaic censoring` right after subject tags when `--no-shuffle` is active, and `--alpha-mask`).
- **Step 3 — Train (Prepare-Only → Execute)**:
  - Dry run: `python -B scripts/train.py <run_dir> --arch <anima|sdxl> --name <lora_name>` (Anima defaults: DiT + ComfyUI-native `train_llm_adapter=true` with frozen cached Qwen3, `dim=64/alpha=64`, `AdamW8bit 1.5e-4 cosine`, `grad_accum=2`, `shift=2.5 + sigmoid_scale=1.3`, real `noise_offset=0.07`, auto-scaled epochs `<=180 -> 12 ep`, `<=320 -> 10 ep`, `>320 -> 8 ep`; checks `shuffle_caption` vs TE-cache compatibility before launch).
  - Execute (only after user approval): append `--execute`.
  - Style-targeted block LR (`--style-focus`, enabled by default) suppresses early layout blocks while focusing capacity on late rendering/style blocks.
- **Step 4 — Weight Forensics**: `python -B scripts/weights.py <weight.safetensors>` to verify zero NaN/Inf, healthy effective rank (`erank`), Early/Mid/Late `||ΔW||_F` separation, and over-cooking guard (`Late MLP max`).
- **Step 5 — Lean 3-Probe Visual Evaluation**:
  - `python -B scripts/eval_style.py --arch <anima|sdxl> --lora <weight.safetensors> --trigger <trigger> --out <run_dir>/eval`
  - Runs **only the 3 essential probes** across `Base (0.0)` vs `0.7` vs `0.8`:
    1. `front_style` — front upper-body portrait (style fidelity, lineart crispness, painterly drift, text/bubble leakage)
    2. `from_behind` — back-view camera angle (`from behind, looking away`, checks viewpoint/geometry preservation)
    3. `outfit_ood` — neutral out-of-domain outfit (checks clothing/accessory prior leakage)
