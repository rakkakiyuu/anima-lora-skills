# Selecting the target style before freezing

The training target comes from the user. A collection can contain several mediums, assistants, reposts, experiments and revisions. Ask what should be learned only when the target is unclear. Do not substitute the newest or largest group for their choice.

## 1. Inventory only

Use Python 3.10+, Pillow and NumPy. Keep source images read-only. Use separate new output folders and never put private images, paths, tags, hashes, review files or local metadata in the public repository.

```sh
python -B scripts/curate.py scan originals review --metadata works.json
```

The metadata option is optional. Keys are exact relative paths with forward slashes. Example:

```json
{
  "set/a.png": {"date":"2022-03-02","work":"work-a","creator":"primary"},
  "set/a-alt.jpg": {"date":"2022-03-02","work":"work-a","creator":"primary"},
  "set/b.png": {"date":"","work":"work-b","creator":"shared credit"}
}
```

Use verified original publication dates. A full ISO date in a path is a fallback hint. An explicit empty date disables inference. Never infer dates from modification times or platform identifiers. A dated parent folder is treated as a work unless overridden. Assign a common work ID to all versions of an original, including mirrors, drafts and derivatives. Verify credits and rights separately. Mixed credits and visual outliers prompt review and cannot identify authorship.

For optional **CPU text localization**, install onnxruntime and opencv-python-headless, then add `--text-model MODEL.onnx` with a trusted PP-OCRv3 DB detector. The tested detector is ch_PP-OCRv3_det_infer.onnx from RapidOCR's rapidocr-onnxruntime 1.2.3 distribution. Use a local model permitted for your project. Weights are neither downloaded nor bundled. This finds possible text regions, not a transcription or a dependable watermark classifier. Inspect tiny, vertical, low-contrast, translucent and non-text marks at full size. Without this option the report explicitly indicates no detector ran. Existing caption tags are clues only.

## 2. Inspect and obtain scope

Open review.html locally with the original folders available. Toggle proposed text and panel boxes, inspect representative works in chronological and appearance order and check the full inventory. Use bounded sheets for agent review. Compare different subjects from nearby periods and similar subjects across periods. Check independent examples for repeated differences in linework, shapes, colors, lighting and surface treatment. Separate a change in subject, scan quality, medium or completion from evolution of the target style.

The inventory uses one representative per work, robustly scaled pixel statistics and exploratory appearance groups. Candidate intervals compare the median of adjacent windows of independent works. Scores are descriptive distances. The list is capped and does not establish a precise date, a number of styles or a causal explanation. Few examples, uneven coverage, missing dates or a homogeneous collection may yield no reliable split. Use original metadata and user references to resolve uncertainty.

**Stop before selecting or freezing** if the user has not specified which period or reference group to use. Show the available date range, undated count, work counts, representative examples, candidate differences and uncertainty. Offer the whole collection or a user-defined range. Wait for the choice and record its source in the private task record. If the user already defined scope, honor it without asking twice. With no dates, present visual groups. Use the confirmed whole collection as the review pool only if authorized, then exclude non-target groups. Choosing scope never authorizes training.

## 3. Review and derive

Edit review.csv, keeping its row identifiers and evidence columns intact. Complete every in-scope action and reason based on visual inspection. Uncertain cases stay pending and block selection. Date boundaries are inclusive, excluding undated images from a bounded range. Use the exact authorized dates in place of START and END, or use `--confirmed-all` for a user-approved complete review pool.

```sh
python -B scripts/curate.py select review selected --confirmed-range START END
```

- `keep` selects one usable original per work by default. For small sets, keep informative differences even in a small region, such as a change in expression, hand position or lighting. Record why each adds information. Check work_families and effective_images_by_family in dataset_meta.json after repeats. Near hashes are advisory. Avoid lossy --dupe-dist in prepare_raw.py. Multiple genuinely different variants may share a split only after explicit review of both rows (distinct=yes). Choose the cleanest high-quality version. Verify captions even if copied.
- `holdout` reserves an independent original outside training. Reserve separate examples for screening and confirmation. The command checks work identity and close visual matches. For unrelated images with a hash collision mark both distinct columns yes only after inspecting them. Check remaining approximate matches manually.
- `exclude` keeps source files intact. Review low chroma, sparse marks, unpainted areas, layered sketches, backgrounds and intended negative space against the requested medium. Color statistics do not determine whether work is finished.
- `crop` takes one or more reviewed rectangles from a single original, for instance independent comic panels or a clean illustration inside a layout. Inspect for cut anatomy, retained bubbles, seams, subtitles or layout fragments. Irregular gutters may need manual boxes. Never copy a page caption onto a panel.
- Only when requested, `mask` marks reviewed rectangles as zero alpha for loss masking. Require compatible training software and `--alpha-mask`. A mask does not restore hidden art or guarantee no influence on latents. Prefer an existing clean version. Exclude heavily obstructed works.

For crop and mask set boxes to a JSON list such as `[[12,20,400,500],[420,20,810,500]]`. Use EXIF-oriented original pixel coordinates, left/top inclusive and right/bottom exclusive. Suggestions in inventory.json are not applied automatically. Review derived PNGs and write independent captions before freezing. Re-run selection into a new directory for corrections.

## 4. Freeze and verify

Inspect final crops and images. Use comma-separated UTF-8 captions with the trigger first. In selected/censor_review.csv set decision to mosaic, bar, both or generic for actual censorship, even if WD14 missed it. These add censored and the applicable subtype tags (mosaic censoring or bar censor) and remove conflicting uncensored. Use none to clear false positives. Blank retains unflagged captions. Existing positive labels require review. Pixelation alone does not establish censorship. No automatic mosaic detector is included. Older selections without this file need a fresh selection and caption review.

```sh
python -B scripts/audit_dataset.py selected/train --out review/audit.json
python -B scripts/freeze_dataset.py selected/train --out run --arch anima --no-shuffle
python -B scripts/selection.py run
```

Pass the selected train folder only. Keep selection.json and the holdout directory beside it. Use a separate new run directory. The freezer checks scope, source families, selected files, caption completeness, minimum set size and masks. The lock records the actual subsets, captions and configuration. Recheck any newly cropped samples and audit warnings visually. An existing legacy run can still be previewed, but actual execution requires a reviewed freeze. A lock detects drift, not forged reviews or proof of human consent. The user must authorize training independently.
