# End-to-End Runbook (Step 0 ~ Step 5)

Run all commands from the `style-lora-training` repository root (replace `/path/to/...` with your dataset and run directory).

---

## Step 0 — Preflight

```bash
python -B scripts/preflight.py --arch anima
# or for SDXL / Illustrious / NoobAI:
python -B scripts/preflight.py --arch sdxl
```

Confirms `sd-scripts`, Python runtime, base checkpoints/VAE/text encoder, and (if configured) ComfyUI paths.

---

## Step 1 — Quality-First Raw Prep, Audit & Safe-Sheet Review

If starting from multi-source raw downloads (e.g. Pixiv + FANBOX/X), merge and screen quality-first so HD originals supersede compressed thumbnails:

```bash
# Dry run statistics first
python -B scripts/prepare_raw.py --source pixiv=/path/to/pixiv --source local=/path/to/local --out ./dataset_hd --dry-run

# Materialize HD colored PNGs (never upscales; downscales >1280px to 1280px; writes _source_map.tsv)
python -B scripts/prepare_raw.py --source pixiv=/path/to/pixiv --source local=/path/to/local --out ./dataset_hd
```

After WD14 tagging (use `WD14_FORCE_CPU=1` and `PYTHONPATH=<sd_scripts_dir>` to run on CPU without touching an active GPU job, and prepend your trigger without UTF-8 BOM), run the audit and build bounded 413-safe contact sheets:

```bash
python -B scripts/audit_dataset.py ./dataset_hd \
  --trigger my_style \
  --out ./work/my_style_run1/audit.json

python -B scripts/safe_sheets.py \
  --source ./dataset_hd \
  --out ./work/my_style_run1/sheets
```

Two-pass visual review (read at most 6 bounded JPEG sheets per turn):
- Quarantine multi-panel manga grids, FANBOX/promo ad cards, covers/menus, rough doodles, and redundant multi-page expression/bubble diffs (always keep the single cleanest, lowest-text representative per artwork).
- Re-run `audit_dataset.py` after quarantine to confirm resolution, BPP, and tag distribution.

---

## Step 2 — Freeze `dataset.toml`

Standard single-subset freeze (auto-selects `768` or `1024` from native median short side; pass `--no-shuffle` for default Anima cached Qwen3 with DiT + adapter):

```bash
python -B scripts/freeze_dataset.py /path/to/curated_dataset \
  --out ./work/my_style_run1 \
  --arch anima --no-shuffle
```

Optional quality filter (e.g. build a lossless-only run without modifying your source folder, using hardlinks/copies):

```bash
python -B scripts/freeze_dataset.py /path/to/curated_dataset \
  --out ./work/my_style_run1 \
  --arch anima \
  --min-short-side 768 \
  --min-bpp 1.2
```

Optional generic prior balancing (splits any over-represented tag into `major` + `minor` subsets with balanced `num_repeats`, e.g. capping a motif to ≤35% effective training share):

```bash
python -B scripts/freeze_dataset.py /path/to/curated_dataset \
  --out ./work/my_style_run1 \
  --arch anima \
  --balance-tag "school swimsuit" \
  --max-share 0.35
```

Pass `--alpha-mask` only when your dataset carries verified RGBA loss masks.

---

## Step 3 — Train (Prepare-Only → Approved Execute)

Always inspect the prepare-only plan first (writes `run_meta.json`, launches nothing):

```bash
# Anima (default: dit_only + in-model adapter + --style-focus + cosine + shift 2.5)
python -B scripts/train.py ./work/my_style_run1 --arch anima --name my_style_anima_v1

# Anima DiT + adapter with live frozen TE (keeps shuffle_caption=true without training Qwen3 TE)
python -B scripts/train.py ./work/my_style_run1 --arch anima --name my_style_anima_v1 --live-te-shuffle

# Illustrious / NoobAI SDXL (default: unet_te + --style-focus + cosine)
python -B scripts/train.py ./work/my_style_run1 --arch sdxl --name my_style_sdxl_v1
```

After verifying GPU is idle and user approves the plan, execute:

```bash
python -B scripts/train.py ./work/my_style_run1 --arch anima --name my_style_anima_v1 --execute
```

Resume from an epoch state directory if interrupted:

```bash
python -B scripts/train.py ./work/my_style_run1 --arch anima --name my_style_anima_v1 \
  --resume ./work/my_style_run1/weights/my_style_anima_v1-000004-state \
  --initial-epoch 5 --execute
```

---

## Step 4 — Weight Forensics (CPU-only)

```bash
python -B scripts/weights.py ./work/my_style_run1/weights/my_style_anima_v1.safetensors
```

Reject non-finite values. Use Early/Late ratios, effective rank and MLP peaks as diagnostics. Confirm suspected defects against held-out references on the intended inference model.

---

## Step 5 — Lean 3-Probe Visual Evaluation

The default screen uses three example probes (`front_style`, `from_behind`, `outfit_ood`) comparing `Base (0.0)` vs `0.7` vs `0.8` (launches an isolated temporary ComfyUI server on `comfyui_port` and shuts it down automatically on exit):

```bash
python -B scripts/eval_style.py \
  --arch anima \
  --lora ./work/my_style_run1/weights/my_style_anima_v1.safetensors \
  --trigger my_style \
  --out ./work/my_style_run1/eval
```

Outputs a bounded JPEG grid `eval_grid.jpg` (≤1200 px, ≤400 KB) ready for direct visual inspection:
- **Row 1 (`front_style`)**: style fidelity, lineart sharpness vs painterly drift, zero stray bubbles/watermarks.
- **Row 2 (`from_behind`)**: confirms true back-view camera angle still renders cleanly at `0.7 / 0.8`.
- **Row 3 (`outfit_ood`)**: confirms neutral cross-domain outfit renders without artist-specific clothing/accessory leakage.

Replace these prompts with `--probes probes.json` for other subjects, including environments or abstract work. Supply held-out examples via `--references originals`. Use a separate output directory per checkpoint and seed. Choose the screening and confirmation seed ranges so they do not overlap after the per-probe seed offset. Compare multiple held-out seeds and review [the evidence protocol](validation.md) before delivery.
