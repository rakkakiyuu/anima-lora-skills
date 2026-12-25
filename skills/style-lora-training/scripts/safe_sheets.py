"""Self-contained 413-safe bounded JPEG contact-sheet builder for dataset review.

Produces <=30-cell contact sheets capped at <=450 KB JPEG (width <=1200 px) so vision-capable
agents and humans can audit an entire dataset without triggering API payload limits.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _save_bounded(canvas: Image.Image, out_path: Path, max_bytes: int) -> dict:
    cur = canvas.convert("RGB")
    if cur.width > 1200:
        nh = max(1, round(cur.height * 1200 / cur.width))
        cur = cur.resize((1200, nh), Image.Resampling.LANCZOS)
    for _ in range(8):
        for q in (82, 76, 70, 64, 58):
            buf = io.BytesIO()
            cur.save(buf, format="JPEG", quality=q, optimize=True, progressive=True)
            data = buf.getvalue()
            if len(data) <= max_bytes:
                out_path.write_bytes(data)
                return {"path": str(out_path), "bytes": len(data), "width": cur.width, "height": cur.height}
        nw = max(720, int(cur.width * 0.88))
        if nw == cur.width:
            break
        cur = cur.resize((nw, max(1, round(cur.height * nw / cur.width))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    cur.save(buf, format="JPEG", quality=56, optimize=True, progressive=True)
    out_path.write_bytes(buf.getvalue())
    return {"path": str(out_path), "bytes": len(buf.getvalue()), "width": cur.width, "height": cur.height}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build 413-safe bounded JPEG contact sheets.")
    ap.add_argument("--source", type=Path, required=True, help="Dataset folder containing images")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for sheet_NNN.jpg")
    ap.add_argument("--list", type=Path, default=None, help="Optional stem list file (one stem per line)")
    ap.add_argument("--per-sheet", type=int, default=30, help="Images per sheet (default 30, max 30)")
    ap.add_argument("--cols", type=int, default=5, help="Columns per sheet (default 5)")
    ap.add_argument("--cell", type=int, default=220, help="Cell box size in px (default 220)")
    ap.add_argument("--max-kb", type=int, default=440, help="Max JPEG size per sheet in KB (default 440)")
    args = ap.parse_args()

    src = args.source.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    all_imgs = {p.stem: p for p in sorted(src.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
    if args.list:
        stems = [
            ln.split("#", 1)[0].strip().split()[0]
            for ln in args.list.read_text(encoding="utf-8-sig").splitlines()
            if ln.split("#", 1)[0].strip()
        ]
        files = [all_imgs[Path(s).stem] for s in stems if Path(s).stem in all_imgs]
    else:
        files = [all_imgs[k] for k in sorted(all_imgs)]

    if not files:
        print("No matching images found.", file=sys.stderr)
        return 2

    per = max(1, min(30, args.per_sheet))
    cols = max(1, args.cols)
    cell = args.cell
    pad, lh = 8, 20
    manifest = []

    for s_idx in range(0, len(files), per):
        batch = files[s_idx : s_idx + per]
        rows = (len(batch) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * cell + (cols + 1) * pad, rows * (cell + lh) + (rows + 1) * pad), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)
        for i, fp in enumerate(batch):
            r, c = divmod(i, cols)
            x0 = pad + c * (cell + pad)
            y0 = pad + r * (cell + lh + pad)
            with Image.open(fp) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((cell, cell), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0 + (cell - im.width) // 2, y0 + (cell - im.height) // 2))
            draw.text((x0 + 3, y0 + cell + 2), fp.stem[:28], fill=(235, 235, 240))
        sp = out / f"sheet_{s_idx // per + 1:03d}.jpg"
        info = _save_bounded(canvas, sp, args.max_kb * 1024)
        info["stems"] = [f.stem for f in batch]
        manifest.append(info)

    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    max_b = max(m["bytes"] for m in manifest)
    print(f"Generated {len(manifest)} sheets for {len(files)} images in {out} (max {max_b // 1024} KB/sheet)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
