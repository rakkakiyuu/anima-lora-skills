"""Quality-first multi-source raw image screening, deduplication, and normalization.

Key design lessons encoded from real-world artist corpora:
  1. Keep pixel-distinct versions by default. Use quality and similarity hints to review variants.
  2. Separate monochrome/uncolored sketches (chroma pixel share < threshold) and
     low-BPP compressed thumbnails (<768px & <1.2 BPP) cleanly without deleting raw files.
  3. Never upscale during normalization: only downscale oversized originals (> --max-short,
     default 1280px, aligned to multiples of 16) to fast, clean RGB PNGs.
  4. Flag dHash 0..8 near-diff clusters in _source_map.tsv to speed up Pass-1 review of
     multi-page expression/text variants (e.g. Pixiv multi-page diffs).
"""
from __future__ import annotations

import argparse
import hashlib
import collections
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".jpe", ".jfif"}


def _dhash(im: Image.Image, size: int = 8) -> int:
    g = im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    px = np.asarray(g, dtype=np.int16)
    diff = px[:, :-1] < px[:, 1:]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def _color_share(im: Image.Image) -> float:
    thumb = im.convert("RGB")
    thumb.thumbnail((256, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(thumb, dtype=np.int16)
    chroma = arr.max(axis=2) - arr.min(axis=2)
    return float((chroma >= 15).mean())


def main() -> int:
    ap = argparse.ArgumentParser(description="Quality-first multi-source raw merger & HD screener.")
    ap.add_argument("--source", action="append", required=True, metavar="LABEL=PATH",
                    help="Raw source folder as label=path (repeatable, raw folders stay untouched)")
    ap.add_argument("--out", type=Path, required=True, help="Destination dataset folder (RGB PNGs + _source_map.tsv)")
    ap.add_argument("--report", type=Path, default=None, help="Optional JSON inventory path")
    ap.add_argument("--min-short", type=int, default=768, help="Minimum short side for HD keep (default 768)")
    ap.add_argument("--max-short", type=int, default=1280, help="Downscale short side above this (default 1280, never upscales)")
    ap.add_argument("--thumb-bpp", type=float, default=1.20, help="BPP threshold below which <min-short images are flagged as compressed thumbnails")
    ap.add_argument("--min-color-share", type=float, default=0, help="Optional: drop monochrome/uncolored below this chroma share (0 to disable)")
    ap.add_argument("--dupe-dist", type=int, default=-1, help="Optional lossy dHash threshold. Default keeps all pixel differences")
    ap.add_argument("--diff-dist", type=int, default=8, help="64-bit dHash Hamming distance to flag variant/diff clusters (default 8)")
    ap.add_argument("--dry-run", action="store_true", help="Scan and print statistics without writing images")
    args = ap.parse_args()

    sources: list[tuple[str, Path]] = []
    for item in args.source:
        if "=" not in item:
            raise ValueError(f"--source must be LABEL=PATH, got {item!r}")
        lbl, pstr = item.split("=", 1)
        p = Path(pstr).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Source folder not found: {p}")
        if not lbl.strip().replace("-","").replace("_","").isalnum():
            ap.error("Use letters, digits, underscores or hyphens for source labels")
        sources.append((lbl.strip(), p))

    records: list[dict] = []
    unreadable = 0
    for lbl, root in sources:
        for f in sorted(root.rglob("*")):
            if not f.is_file() or f.name.startswith("_") or f.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                with Image.open(f) as im:
                    im.load()
                    if getattr(im, "n_frames", 1) > 1:
                        im.seek(0)
                    im = ImageOps.exif_transpose(im)
                    w, h = im.size
                    h64 = _dhash(im, 8)
                    pixels = hashlib.sha256(im.convert("RGBA").tobytes()).digest()
                    cshare = _color_share(im)
            except Exception:
                unreadable += 1
                continue
            sz = f.stat().st_size
            short = min(w, h)
            bpp = (sz * 8.0) / max(1, w * h)
            is_png = f.suffix.lower() == ".png"
            qscore = (
                (100000 if short >= 1000 else (50000 if short >= args.min_short else 0))
                + (20000 if bpp >= 1.5 else (10000 if bpp >= 1.0 else 0))
                + (5000 if is_png else 0)
                + min(short, 3000)
            )
            records.append({
                "source": lbl, "path": str(f), "name": f.name, "ext": f.suffix.lower(),
                "w": w, "h": h, "short": short, "kb": round(sz / 1024.0, 1),
                "bpp": round(bpp, 2), "color_share": round(cshare, 4),
                "h64": h64, "qscore": qscore, "pixel_key": (w,h,pixels),
            })

    if not records:
        print("No readable images found.", file=sys.stderr)
        return 2

    # Quality-first deduplication: HD lossless originals always beat low-BPP thumbnails
    records.sort(key=lambda r: (-r["qscore"], r["source"], r["name"]))
    unique: list[dict] = []
    kept_hashes: list[int] = []
    seen = {}
    dups = 0
    upgraded_thumbs = 0
    for r in records:
        hit_idx = seen.get(r["pixel_key"], -1)
        for i, kh in enumerate(kept_hashes if args.dupe_dist >= 0 else []):
            if (r["h64"] ^ kh).bit_count() <= args.dupe_dist:
                hit_idx = i
                break
        if hit_idx >= 0:
            dups += 1
            if r["short"] < args.min_short and unique[hit_idx]["short"] >= 1000:
                upgraded_thumbs += 1
        else:
            seen[r["pixel_key"]] = len(unique)
            unique.append(r)
            kept_hashes.append(r["h64"])

    mono = [r for r in unique if args.min_color_share > 0 and r["color_share"] < args.min_color_share]
    colored = [r for r in unique if not (args.min_color_share > 0 and r["color_share"] < args.min_color_share)]
    low_thumbs = [r for r in colored if r["short"] < args.min_short and r["bpp"] < args.thumb_bpp]
    small_other = [r for r in colored if r["short"] < args.min_short and r["bpp"] >= args.thumb_bpp]
    hd_keep = [r for r in colored if r["short"] >= args.min_short]

    print(f"Scanned {len(records)} readable raw images (unreadable={unreadable})")
    print(f"  Quality-first dedup (dHash<={args.dupe_dist}): unique={len(unique)}, dups={dups}, thumbs_upgraded_by_HD={upgraded_thumbs}")
    print(f"  Excluded monochrome (<{args.min_color_share}): {len(mono)} | low-BPP thumbs: {len(low_thumbs)} | other <{args.min_short}px: {len(small_other)}")
    print(f"  HD colored kept (>={args.min_short}px): {len(hd_keep)}  {dict(collections.Counter(r['source'] for r in hd_keep))}")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({
            "raw_total": len(records), "unique": len(unique), "dups": dups,
            "upgraded_thumbs": upgraded_thumbs, "mono": len(mono),
            "low_bpp_thumbs": len(low_thumbs), "small_other": len(small_other),
            "hd_kept": len(hd_keep), "by_source": dict(collections.Counter(r["source"] for r in hd_keep)),
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.dry_run or not hd_keep:
        return 0

    # Deterministic output order + flag near-diff clusters (dHash <= diff_dist)
    hd_keep.sort(key=lambda r: (r["source"], r["name"]))
    by_q = sorted(hd_keep, key=lambda r: (-r["qscore"], r["name"]))
    reps: list[dict] = []
    near_diff_of: dict[str, str] = {}
    for r in by_q:
        hit = next((rep for rep in reps if (r["h64"] ^ rep["h64"]).bit_count() <= args.diff_dist), None)
        if hit is not None:
            near_diff_of[r["path"]] = hit["name"]
        else:
            reps.append(r)

    dst = args.out.resolve()
    dst.mkdir(parents=True, exist_ok=False)
    rows = ["stem\tsource\torig_name\torig_w\torig_h\torig_bpp\tnew_w\tnew_h\tnear_diff_of\torig_path"]
    for idx, r in enumerate(hd_keep, 1):
        prefix = r["source"][:3].lower()
        stem = f"{prefix}_{idx:04d}"
        with Image.open(r["path"]) as im:
            im.load()
            if getattr(im, "n_frames", 1) > 1:
                im.seek(0)
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "P"):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                im = bg
            else:
                im = im.convert("RGB")
            w, h = im.size
            short = min(w, h)
            if args.max_short > 0 and short > args.max_short:
                scale = args.max_short / float(short)
                nw = max(16, (round(w * scale) // 16) * 16)
                nh = max(16, (round(h * scale) // 16) * 16)
                im = im.resize((nw, nh), Image.Resampling.LANCZOS)
            else:
                nw, nh = w, h
            im.save(dst / f"{stem}.png", format="PNG", compress_level=4)
        rows.append(f"{stem}\t{r['source']}\t{r['name']}\t{r['w']}\t{r['h']}\t{r['bpp']}\t{nw}\t{nh}\t{near_diff_of.get(r['path'], '')}\t{r['path']}")

    (dst / "_source_map.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Materialized {len(hd_keep)} HD PNGs -> {dst} (near-diffs flagged: {len(near_diff_of)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
