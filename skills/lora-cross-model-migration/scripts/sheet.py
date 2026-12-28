"""Build labeled contact sheets for visual curation and side-by-side comparison.

Supports optional `--ref-dir` to pin each group's no-artist reference image (`ref_gXX.png`)
at the start of its group block, and `--per-group-dir` to emit crisp per-group sheets.
"""
from __future__ import annotations

import argparse
import re
import io
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageDraw


def save_preview(canvas, path):
    """Bound both axes and the encoded JPEG size, including tall comparisons."""
    canvas.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    for side in (1200, 1000, 800, 600, 400):
        canvas.thumbnail((side, side), Image.Resampling.LANCZOS)
        for quality in (92, 82, 70):
            buf = io.BytesIO()
            canvas.save(buf, "JPEG", quality=quality, optimize=True)
            if buf.tell() <= 400_000:
                path.write_bytes(buf.getvalue())
                return
    raise ValueError("Cannot fit preview into 400 KB")


def make_sheet(items: list[tuple[Path, str]], out_path: Path, cols: int = 6, cell_w: int = 280, cell_h: int = 340) -> None:
    if not items:
        raise ValueError("no items to render")
    label_h = 26
    pad = 8
    rows = (len(items) + cols - 1) // cols
    W = cols * (cell_w + pad) + pad
    H = rows * (cell_h + label_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (26, 26, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, (img_p, label) in enumerate(items):
        r, c = divmod(idx, cols)
        x = pad + c * (cell_w + pad)
        y = pad + r * (cell_h + label_h + pad)
        with Image.open(img_p) as im:
            im = im.convert("RGB")
            im.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
            ox = x + (cell_w - im.width) // 2
            oy = y + (cell_h - im.height) // 2
            canvas.paste(im, (ox, oy))
        color = (255, 220, 100) if label.startswith("REF ") else (235, 235, 235)
        draw.text((x + 4, y + cell_h + 4), label[:48], fill=color)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_preview(canvas, out_path)
    print(f"Saved {out_path} ({canvas.width}x{canvas.height}, {len(items)} cells)")


def _group_id(stem: str) -> int | None:
    m = re.match(r"^g(\d+)_", stem)
    return int(m.group(1)) if m else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cols", type=int, default=6)
    p.add_argument("--prefix", type=str, default="")
    p.add_argument("--cell-w", type=int, default=280)
    p.add_argument("--cell-h", type=int, default=340)
    p.add_argument("--ref-dir", type=Path, default=None, help="Optional folder containing no-artist ref_gXX.png images")
    p.add_argument("--per-group-dir", type=Path, default=None, help="Optional folder to also write per-group sheets gXX.jpg (with REF pinned first)")
    a = p.parse_args()

    imgs = sorted(a.folder.glob(f"{a.prefix}*.png"))
    if not imgs:
        raise ValueError(f"no matching PNGs in {a.folder} (prefix={a.prefix!r})")

    by_group: dict[int, list[Path]] = defaultdict(list)
    ungrouped: list[Path] = []
    for im in imgs:
        gi = _group_id(im.stem)
        if gi is not None:
            by_group[gi].append(im)
        else:
            ungrouped.append(im)

    items: list[tuple[Path, str]] = []
    if by_group:
        for gi in sorted(by_group):
            g_items: list[tuple[Path, str]] = []
            if a.ref_dir is not None:
                ref_p = a.ref_dir / f"ref_g{gi:02d}.png"
                if ref_p.is_file():
                    g_items.append((ref_p, f"REF g{gi:02d} (no-artist)"))
            g_items.extend((im, im.stem) for im in by_group[gi])
            if a.per_group_dir is not None:
                make_sheet(g_items, a.per_group_dir / f"g{gi:02d}.jpg", cols=a.cols, cell_w=a.cell_w, cell_h=a.cell_h)
            items.extend(g_items)
    items.extend((im, im.stem) for im in ungrouped)
    make_sheet(items, a.out, cols=a.cols, cell_w=a.cell_w, cell_h=a.cell_h)


if __name__ == "__main__":
    main()
