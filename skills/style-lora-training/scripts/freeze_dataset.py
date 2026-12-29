"""Freeze a clean, BOM-free dataset.toml for Anima or SDXL/Illustrious style LoRA training.

Supports:
  - Automatic native-resolution selection (768 vs 1024 from median short side)
  - Optional non-destructive quality filtering (--min-short-side / --min-bpp) into <out>/subset_*
  - Optional artist-agnostic prior balancing (--balance-tag <tag> --max-share 0.35)
    which splits matching vs non-matching samples into two subsets with computed num_repeats
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".jpe", ".jfif"}
SUBJECT_HEAD_TAGS = frozenset({
    "1girl", "2girls", "3girls", "multiple girls",
    "1boy", "2boys", "multiple boys", "solo", "solo focus",
})
CENSOR_PROMOTE_ORDER = ("censored", "bar censor", "mosaic censoring")


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        raise FileExistsError(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _write_caption(src: Path, dst: Path, *, promote_censor: bool, choice: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        raise FileExistsError(dst)
    if not promote_censor and not choice:
        _link_or_copy(src, dst)
        return
    tags = [t.strip() for t in src.read_text(encoding="utf-8-sig", errors="replace").split(",") if t.strip()]
    if not tags:
        dst.write_text("", encoding="utf-8")
        return
    from caption_review import resolve
    tags = resolve(tags,choice)
    lower_map = {t.lower(): t for t in tags}
    c_present = [lower_map[c] for c in CENSOR_PROMOTE_ORDER if c in lower_map]
    if not c_present:
        dst.write_text(", ".join(tags) + "\n", encoding="utf-8")
        return
    c_set = set(CENSOR_PROMOTE_ORDER)
    trig = tags[0]
    rest = [t for t in tags[1:] if t.lower() not in c_set]
    head = [t for t in rest if t.lower() in SUBJECT_HEAD_TAGS]
    tail = [t for t in rest if t.lower() not in SUBJECT_HEAD_TAGS]
    dst.write_text(", ".join([trig] + head + c_present + tail) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Freeze dataset.toml for style-lora-training.")
    ap.add_argument("dataset", type=Path, help="Curated dataset folder (images + .txt captions)")
    ap.add_argument("--out", type=Path, required=True, help="Run directory to write dataset.toml and optional subsets")
    ap.add_argument("--arch", choices=("anima", "sdxl"), required=True)
    ap.add_argument("--resolution", type=int, default=0, help="0 = auto (1024 if median short >= 820 else 768)")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--keep-tokens", type=int, default=1)
    ap.add_argument("--caption-dropout", type=float, default=0.05)
    ap.add_argument("--no-shuffle", action="store_true", help="Disable caption shuffling (required if caching TE outputs)")
    ap.add_argument("--alpha-mask", action="store_true", help="Enable alpha_mask = true in subsets")
    ap.add_argument("--min-short-side", type=int, default=0, help="Optional filter: keep only short_side >= N")
    ap.add_argument("--min-bpp", type=float, default=0.0, help="Optional filter: keep only bits-per-pixel >= X")
    ap.add_argument("--balance-tag", default="", help="Optional generic tag to cap via multi-subset repeats")
    ap.add_argument("--max-share", type=float, default=0.35, help="Target max effective share for --balance-tag (default 0.35)")
    ap.add_argument("--promote-censor-tags", action="store_true", help="Promote censored / bar censor / mosaic censoring right after subject tags in frozen captions")
    args = ap.parse_args()

    src_dir = args.dataset.resolve()
    out_dir = args.out.resolve()
    if not src_dir.is_dir():
        print(f"Dataset not found: {src_dir}", file=sys.stderr)
        return 2

    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from selection import check_selection, snapshot
    from caption_review import decisions, resolve
    selection_hash = check_selection(src_dir,args.alpha_mask)
    records = json.loads((src_dir.parent/"selection.json").read_text(encoding="utf8"))["files"]
    choices = decisions(src_dir, records)
    if out_dir.is_relative_to(src_dir.parent) or src_dir.parent.is_relative_to(out_dir):
        raise ValueError("Use a separate run directory")
    if any((out_dir/name).exists() for name in ("subset_all","subset_major","subset_minor","subset_filtered","dataset.toml","selection-lock.json")):
        raise ValueError("Use a new run directory for each freeze")
    imgs = sorted(p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not imgs:
        print(f"No images found in {src_dir}", file=sys.stderr)
        return 2

    kept: list[tuple[Path, int, float, set[str]]] = []
    skipped = 0
    for imf in imgs:
        cap = imf.with_suffix(".txt")
        if not cap.is_file():
            skipped += 1
            continue
        with Image.open(imf) as im:
            w, h = im.size
        short = min(w, h)
        bpp = (imf.stat().st_size * 8.0) / max(1, w * h)
        if short < args.min_short_side or bpp < args.min_bpp:
            skipped += 1
            continue
        words = [t.strip() for t in cap.read_text(encoding="utf-8-sig").split(",") if t.strip()]
        tags = {t.lower() for t in resolve(words, choices.get(cap.name))}
        kept.append((imf, short, bpp, tags))

    if len(kept) < 16:
        print(f"Too few kept images ({len(kept)}). Relax filters or check captions.", file=sys.stderr)
        return 2

    shorts = sorted(x[1] for x in kept)
    med_short = shorts[len(shorts) // 2]
    reso = args.resolution if args.resolution > 0 else (1024 if med_short >= 820 else 768)
    bucket_step = 16 if args.arch == "anima" else 64

    out_dir.mkdir(parents=True, exist_ok=True)
    need_materialise = (
        (args.min_short_side > 0)
        or (args.min_bpp > 0.0)
        or bool(args.balance_tag.strip())
        or bool(choices)
        or args.promote_censor_tags
    )
    subsets: list[dict] = []

    if not need_materialise:
        subsets.append({"image_dir": src_dir, "num_repeats": 1, "images": len(kept), "role": "full"})
    elif args.balance_tag.strip():
        bt = args.balance_tag.strip().lower()
        major = [x for x in kept if bt in x[3]]
        minor = [x for x in kept if bt not in x[3]]
        if not major or not minor:
            sub_dir = out_dir / "subset_all"
            for imf, _, _, _ in kept:
                _link_or_copy(imf, sub_dir / imf.name)
                _write_caption(imf.with_suffix(".txt"), sub_dir / imf.with_suffix(".txt").name, promote_censor=args.promote_censor_tags, choice=choices.get(imf.with_suffix(".txt").name, ""))
            subsets.append({"image_dir": sub_dir, "num_repeats": 1, "images": len(kept), "role": "filtered_all"})
        else:
            # Compute integer repeat multiplier for minor subset so major/(major + minor*rep) <= max_share
            target = max(0.15, min(0.85, args.max_share))
            needed_minor_eff = len(major) * (1.0 - target) / target
            minor_rep = max(1, min(4, int(math.ceil(needed_minor_eff / len(minor)))))
            for role, group, rep in (("major", major, 1), ("minor", minor, minor_rep)):
                sub_dir = out_dir / f"subset_{role}"
                for imf, _, _, _ in group:
                    _link_or_copy(imf, sub_dir / imf.name)
                    _write_caption(imf.with_suffix(".txt"), sub_dir / imf.with_suffix(".txt").name, promote_censor=args.promote_censor_tags, choice=choices.get(imf.with_suffix(".txt").name, ""))
                subsets.append({"image_dir": sub_dir, "num_repeats": rep, "images": len(group), "role": role})
    else:
        sub_dir = out_dir / "subset_filtered"
        for imf, _, _, _ in kept:
            _link_or_copy(imf, sub_dir / imf.name)
            _write_caption(imf.with_suffix(".txt"), sub_dir / imf.with_suffix(".txt").name, promote_censor=args.promote_censor_tags, choice=choices.get(imf.with_suffix(".txt").name, ""))
        subsets.append({"image_dir": sub_dir, "num_repeats": 1, "images": len(kept), "role": "filtered"})

    shuffle_val = "false" if args.no_shuffle else "true"
    dropout_val = "0" if args.no_shuffle else str(args.caption_dropout)
    alpha_line = "\nalpha_mask = true" if args.alpha_mask else ""

    subset_blocks = []
    for s in subsets:
        idir = str(s["image_dir"]).replace("\\", "/")
        subset_blocks.append(
            f'[[datasets.subsets]]\nimage_dir = {json.dumps(idir, ensure_ascii=False)}\nnum_repeats = {s["num_repeats"]}{alpha_line}'
        )

    toml_text = (
        "[general]\n"
        f"resolution = [{reso}, {reso}]\n"
        "enable_bucket = true\n"
        "min_bucket_reso = 512\n"
        "max_bucket_reso = 1536\n"
        f"bucket_reso_steps = {bucket_step}\n"
        'caption_extension = ".txt"\n'
        f"shuffle_caption = {shuffle_val}\n"
        f"keep_tokens = {args.keep_tokens}\n"
        f"caption_dropout_rate = {dropout_val}\n\n"
        "[[datasets]]\n"
        f"batch_size = {args.batch_size}\n\n"
        + "\n\n".join(subset_blocks)
        + "\n"
    )

    toml_path = out_dir / "dataset.toml"
    toml_path.write_text(toml_text, encoding="utf-8")

    eff_images = sum(s["images"] * s["num_repeats"] for s in subsets)
    family = {Path(r["file"]).name: str(r["family"]) for r in records}
    exposure = {}
    for subset in subsets:
        for image in Path(subset["image_dir"]).iterdir():
            if image.suffix.lower() in IMAGE_EXTS:
                key = family[image.name]
                exposure[key] = exposure.get(key, 0) + subset["num_repeats"]
    meta = {
        "work_families": len(exposure),
        "effective_images_by_family": exposure,
        "reviewed_censor_tags": choices,
        "selection_sha256": selection_hash,
        "source_dataset": str(src_dir),
        "arch": args.arch,
        "resolution": reso,
        "bucket_reso_steps": bucket_step,
        "kept_images": len(kept),
        "skipped_images": skipped,
        "effective_images_per_epoch": eff_images,
        "median_short_side": med_short,
        "min_short_side": args.min_short_side,
        "min_bpp": args.min_bpp,
        "balance_tag": args.balance_tag or None,
        "alpha_mask": args.alpha_mask,
        "shuffle_caption": not args.no_shuffle,
        "subsets": [{**s, "image_dir": str(s["image_dir"])} for s in subsets],
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    (out_dir/"selection-lock.json").write_text(json.dumps(snapshot(out_dir,meta)),encoding="utf8")
    print(f"Frozen dataset.toml -> {toml_path}")
    print(f"  arch={args.arch} | reso={reso} (step {bucket_step}) | kept={len(kept)} skipped={skipped} | eff_imgs/ep={eff_images}")
    for s in subsets:
        print(f"  subset[{s['role']}]: {s['images']} imgs x {s['num_repeats']} repeats -> {s['image_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
