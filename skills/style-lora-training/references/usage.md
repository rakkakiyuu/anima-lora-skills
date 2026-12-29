# Style LoRA user guide

[English](usage.md) · [简体中文](usage.zh-CN.md) · [日本語](usage.ja-JP.md)

Run commands from the skill directory with Python 3.10+ in a virtual environment. Replace originals, review, selected and run with your own directories outside the repository. Use licensed works and keep originals read-only. These commands do not start training.

## 1. Build an inventory

For a standalone setup copy config.example.json to config.json and fill in your local paths. The full installer supports shared settings. Review needs no GPU.

```sh
python -m pip install -r requirements.txt
python -B scripts/curate.py scan originals review
```

Add `--metadata works.json` to the scan command for dates and related images. Follow the [metadata example](curation.md). Use relative paths and give all variants of one artwork the same work ID. Different pages of a publication may be independent works. Verify the source before grouping. Leave uncertain dates empty. For optional text localization install `python -m pip install -r requirements-ocr.txt` and add `--text-model detector.onnx` with a trusted PP-OCRv3 DB detector.

Open review/review.html. Compare similar subjects over time and different subjects from the same period. Look for changes in linework, shape, color, lighting and texture. Account for medium and scan quality. Present examples and uncertainties, then wait for the user to choose a period, visual group or the full pool unless they already chose.

## 2. Select works and variants

Fill action and reason in review/review.csv. Choose keep, exclude, holdout or crop. Only use mask on request with a compatible backend. See [box coordinates](curation.md). Inspect originals for watermarks, subtitles, bubbles and panel edges. Prefer clean sources or complete individual panels. Compare sketches and unfinished areas against the intended medium.

In a small set, a local expression, gesture, garment detail or light change can add useful information. Set distinct=yes on every retained version of a work and describe the difference. Keep the entire family in one split. Choose one clean version for re-encodes, resizes or watermark changes. Similarity hashes miss some variants and can match unrelated images. Avoid lossy --dupe-dist for raw preparation. Reserve independent works for evaluation.

```sh
python -B scripts/curate.py select review selected --confirmed-range 2020-01-01 2022-12-31
```

Replace the example dates with the confirmed inclusive range. This excludes undated images. Use `--confirmed-all` instead of the range only with approval for the full review pool. Exclude non-target groups manually.

## 3. Check the captions

Inspect the final training images and same-stem UTF-8 txt files in selected/train. Put the trigger first and separate tags with commas. Re-caption crops. WD14 suggestions are optional. In selected/censor_review.csv edit only decision.

|Decision|Frozen labels|
|---|---|
|mosaic|censored and mosaic censoring|
|bar|censored and bar censor|
|both|all three tags|
|generic|censored only when the subtype is unclear|
|none|clear false positives for these three tags|
|blank|retain unflagged captions when nothing is observed|

Distinguish censorship from pixel art, compression and patterns. Existing positive tags require review. Supply missing labels yourself. There is no automatic mosaic detector. Confirmed positive decisions remove duplicate and contradictory uncensored tags in the frozen copy. Source captions remain unchanged.

## 4. Freeze and preview

```sh
python -B scripts/audit_dataset.py selected/train --out review/audit.json
python -B scripts/freeze_dataset.py selected/train --out run --arch anima --no-shuffle
python -B scripts/selection.py run
python -B scripts/preflight.py --arch anima
python -B scripts/train.py run --arch anima --name style_trial
```

Keep at least 16 eligible training images plus independent holdouts. Inspect work_families and effective_images_by_family in run/dataset_meta.json. Counts include repeats. Reduce redundant versions if one work dominates. Re-freeze after editing data or review decisions. Older selections without a review table require a fresh selection into a new directory.

The last two steps require configured training paths. See the [runbook](runbook.md). For SDXL use sdxl and omit --no-shuffle. Obtain separate approval for training. Evaluate fidelity, artifacts and image integrity against held-out references. Record prompt control separately.
