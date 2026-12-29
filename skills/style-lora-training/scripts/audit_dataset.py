"""Artist-agnostic dataset quality, compression (BPP), and prior-skew auditor.

Checks:
  1. Image resolution distribution & low-BPP compressed thumbnail risk
  2. Caption hygiene (missing captions, UTF-8 BOM, trigger-first placement)
  3. Universal high-frequency concept skew (any non-trigger tag >= --skew-threshold)
  4. Viewpoint balance (front vs from-behind) & text/speech-bubble/censor exposure
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".jpe", ".jfif"}

VIEWPOINT_TAGS = ("looking at viewer", "from behind", "looking back", "from side", "pov")
CONTAMINATION_TAGS = (
    "speech bubble", "thought bubble", "comic", "4koma", "sound effects",
    "japanese text", "english text", "text focus", "cover page", "doujin cover",
    "multiple views", "split screen", "censored", "bar censor", "mosaic censoring",
    "monochrome", "greyscale", "sketch", "lineart", "unfinished", "wip",
    "watermark", "sample watermark", "signature", "username", "artist name",
    "subtitle", "subtitles", "chinese text", "text", "collaboration", "multiple artists",
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit a curated style LoRA dataset before training.")
    ap.add_argument("dataset", type=Path, help="Curated dataset directory (images + .txt captions)")
    ap.add_argument("--trigger", default="", help="Expected trigger word pinned at position 0")
    ap.add_argument("--skew-threshold", type=float, default=0.50, help="Warn on non-trigger tags >= this share (default 0.50)")
    ap.add_argument("--thumb-short", type=int, default=768, help="Short-side threshold for thumbnail risk check")
    ap.add_argument("--thumb-bpp", type=float, default=1.20, help="Bits-per-pixel threshold for compressed-thumbnail warning")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    args = ap.parse_args()

    ds = args.dataset.resolve()
    if not ds.is_dir():
        print(f"Dataset directory not found: {ds}", file=sys.stderr)
        return 2

    imgs = sorted(p for p in ds.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not imgs:
        print(f"No images found in {ds}", file=sys.stderr)
        return 2

    shorts: list[int] = []
    bpps: list[float] = []
    ext_counts = collections.Counter()
    low_bpp_thumbs: list[dict] = []
    rgba_masked = 0
    missing_caps = 0
    bom_count = 0
    trigger_mismatch = 0
    first_tags = collections.Counter()
    tag_counts = collections.Counter()
    tag_lengths: list[int] = []
    censor_generic_only = 0
    censor_positions: list[int] = []

    for imf in imgs:
        ext_counts[imf.suffix.lower()] += 1
        size_bytes = imf.stat().st_size
        with Image.open(imf) as im:
            w, h = im.size
            if im.mode in ("RGBA", "LA"):
                alpha = im.getchannel("A")
                if alpha.getextrema()[0] < 255:
                    rgba_masked += 1
        short = min(w, h)
        bpp = (size_bytes * 8.0) / max(1, w * h)
        shorts.append(short)
        bpps.append(bpp)
        if short < args.thumb_short and bpp < args.thumb_bpp:
            low_bpp_thumbs.append({
                "file": imf.name,
                "width": w,
                "height": h,
                "kb": round(size_bytes / 1024.0, 1),
                "bpp": round(bpp, 2),
            })

        cap = imf.with_suffix(".txt")
        if not cap.is_file():
            missing_caps += 1
            continue
        raw = cap.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            bom_count += 1
        parts = [t.strip() for t in raw.decode("utf-8-sig", errors="replace").split(",") if t.strip()]
        tag_lengths.append(len(parts))
        if parts:
            first_tags[parts[0]] += 1
            if args.trigger and parts[0].lower() != args.trigger.lower():
                trigger_mismatch += 1
        lower_parts = [p.lower() for p in parts]
        tset = set(lower_parts) | {t.replace("_", " ") for t in lower_parts}
        for t in tset:
            tag_counts[t] += 1
        if "censored" in tset:
            if "bar censor" not in tset and "mosaic censoring" not in tset:
                censor_generic_only += 1
            for ct in ("censored", "bar censor", "mosaic censoring"):
                if ct in lower_parts:
                    censor_positions.append(lower_parts.index(ct))

    n = len(imgs)
    shorts_s = sorted(shorts)
    bpps_s = sorted(bpps)
    med_short = shorts_s[n // 2]
    recommended_reso = 1024 if med_short >= 820 else 768

    trigger_l = args.trigger.lower() if args.trigger else (first_tags.most_common(1)[0][0].lower() if first_tags else "")
    skew_tags = [
        {"tag": t, "count": c, "share": round(c / n, 3)}
        for t, c in tag_counts.most_common()
        if t != trigger_l and (c / n) >= args.skew_threshold
    ]

    warnings: list[str] = []
    if missing_caps:
        warnings.append(f"{missing_caps} images are missing .txt captions.")
    if bom_count:
        warnings.append(f"{bom_count} captions contain UTF-8 BOM (breaks keep_tokens=1 trigger matching).")
    if trigger_mismatch:
        warnings.append(f"{trigger_mismatch} captions do not start with trigger '{args.trigger}'.")
    thumb_share = len(low_bpp_thumbs) / n
    if thumb_share >= 0.25:
        warnings.append(
            f"{len(low_bpp_thumbs)}/{n} ({100*thumb_share:.1f}%) images are low-BPP (<{args.thumb_bpp}) & <{args.thumb_short}px "
            f"(compressed thumbnail risk: fine lineart may drift painterly at 1024px; consider 768px or filtering)."
        )
    visible_tags = ("text", "japanese text", "english text", "chinese text", "text focus",
                    "watermark", "sample watermark", "speech bubble", "thought bubble",
                    "subtitle", "subtitles", "sound effects", "signature", "username",
                    "artist name", "comic", "4koma")
    counts = [f"{t}={tag_counts[t]}/{n}" for t in visible_tags if tag_counts[t]]
    if counts:
        warnings.append("Visual review required for caption hints: " + ", ".join(counts)
                        + ". Inspect originals for missed or false tags before selection.")
    if tag_counts["from behind"] / n < 0.05:
        warnings.append(
            f"Low 'from behind' share ({tag_counts['from behind']}/{n}, {100*tag_counts['from behind']/n:.1f}%): "
            f"keep --style-focus enabled so early layout layers do not hijack base camera angles."
        )
    if len(skew_tags) >= 5:
        warnings.append(
            f"{len(skew_tags)} non-trigger tags appear in >={int(args.skew_threshold*100)}% of images: "
            f"use gentle TE LR (<=2e-5) or --balance-tag if a single outfit/motif dominates."
        )
    if censor_generic_only:
        warnings.append(
            f"{censor_generic_only} censored caption(s) lack explicit 'bar censor' or 'mosaic censoring' subtype: "
            f"verify visually and add the exact censor subtype for clean decoupling."
        )
    if tag_counts["censored"] / n >= 0.40 and censor_positions:
        med_cpos = sorted(censor_positions)[len(censor_positions) // 2]
        if med_cpos > 12:
            warnings.append(
                f"High censor share ({tag_counts['censored']}/{n}, {100*tag_counts['censored']/n:.1f}%) with censor tags "
                f"buried at median index {med_cpos}: pass --promote-censor-tags in freeze_dataset.py (essential when --no-shuffle)."
            )

    report = {
        "dataset": str(ds),
        "images": n,
        "extensions": dict(ext_counts),
        "rgba_alpha_masked": rgba_masked,
        "resolution": {
            "short_min": shorts_s[0],
            "short_p10": shorts_s[n // 10],
            "short_median": med_short,
            "short_p90": shorts_s[min(n - 1, (9 * n) // 10)],
            "short_max": shorts_s[-1],
            "under_512": sum(1 for x in shorts if x < 512),
            "under_768": sum(1 for x in shorts if x < 768),
            "ge_1024": sum(1 for x in shorts if x >= 1024),
            "recommended_train_resolution": recommended_reso,
        },
        "compression": {
            "bpp_p10": round(bpps_s[n // 10], 2),
            "bpp_median": round(bpps_s[n // 2], 2),
            "low_bpp_thumb_count": len(low_bpp_thumbs),
            "low_bpp_thumb_share": round(thumb_share, 3),
        },
        "captions": {
            "missing": missing_caps,
            "bom_count": bom_count,
            "trigger_mismatch": trigger_mismatch,
            "top_first_tags": first_tags.most_common(3),
            "avg_tags": round(sum(tag_lengths) / max(1, len(tag_lengths)), 1),
        },
        "high_freq_skew": skew_tags,
        "viewpoint": {t: {"count": tag_counts[t], "share": round(tag_counts[t] / n, 3)} for t in VIEWPOINT_TAGS},
        "contamination": {t: {"count": tag_counts[t], "share": round(tag_counts[t] / n, 3)} for t in CONTAMINATION_TAGS if tag_counts[t] > 0},
        "warnings": warnings,
    }

    print(f"Dataset: {ds}")
    print(f"  Images     : {n}  {dict(ext_counts)}  (alpha_masked={rgba_masked})")
    print(f"  Short side : min={shorts_s[0]} p10={shorts_s[n//10]} med={med_short} p90={shorts_s[min(n-1,(9*n)//10)]} max={shorts_s[-1]} -> rec_reso={recommended_reso}")
    print(f"  BPP        : p10={bpps_s[n//10]:.2f} med={bpps_s[n//2]:.2f} | low-BPP thumbs (<{args.thumb_short}px & <{args.thumb_bpp}bpp): {len(low_bpp_thumbs)} ({100*thumb_share:.1f}%)")
    print(f"  Captions   : missing={missing_caps} BOM={bom_count} trigger_mismatch={trigger_mismatch} avg_tags={report['captions']['avg_tags']}")
    print("  Viewpoint  : " + ", ".join(f"{t}={tag_counts[t]} ({100*tag_counts[t]/n:.1f}%)" for t in VIEWPOINT_TAGS))
    if report["contamination"]:
        print("  Risk tags  : " + ", ".join(f"{t}={v['count']} ({100*v['share']:.1f}%)" for t, v in report["contamination"].items()))
    if skew_tags:
        print(f"  High-freq (>={int(args.skew_threshold*100)}%): " + ", ".join(f"{x['tag']}({100*x['share']:.0f}%)" for x in skew_tags[:12]))
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  - {w}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nAudit report written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
