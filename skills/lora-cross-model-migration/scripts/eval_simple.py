"""Minimal 0.8-weight evaluation: outfit Teacher vs Anima restoration, Base unseen-outfit check, and quick OOD check."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from PIL import Image, ImageDraw

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from config import load_config
from groups import override_negatives, put, read

TEACHER_QUALITY = "masterpiece, best quality, highres, clean lineart, balanced lighting, natural colors, 1girl, solo"
TEACHER_NEG = (
    "nsfw, nude, suggestive, bad anatomy, extra limbs, extra people, 2girls, multiple girls, "
    "watermark, text, cropped, out of frame, dark background"
)
ANIMA_QUALITY = "masterpiece, best quality, score_7, highres, 1girl, solo"
ANIMA_NEG = (
    "worst quality, low quality, score_1, score_2, score_3, bad anatomy, extra limbs, "
    "extra people, 2girls, multiple girls, watermark, text, blurry"
)

# Minimal 2 unseen cross-style outfits for Identity-Only / Base (Appearance) groups (1 seed each, Anima 0.8 only)
BASE_UNSEEN_OUTFITS = [
    ("maid", "maid outfit, black dress, white apron, maid headdress, white thighhighs, black footwear"),
    ("sailor", "serafuku, blue sailor collar, white shirt, red neckerchief, pleated blue skirt, white socks, black loafers"),
]


def _detect_base_group(run: Path, override: int | None) -> int | None:
    if override is not None:
        return override if override > 0 else None
    manifest_path = run / "author-groups.json"
    if not manifest_path.is_file():
        return None
    manifest = read(manifest_path)
    base_idx = manifest.get("base_index")
    if base_idx is None:
        return None
    for pos, g in enumerate(manifest.get("groups", []), 1):
        if g.get("index") == base_idx and "variant" not in g:
            return pos
    return None


def cmd_plan(args) -> None:
    run = args.run.resolve()
    weight = args.weight.resolve(strict=True)
    out = args.eval_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    src = read(run / "author-source.json")
    groups_doc = read(run / "groups.json")
    groups = groups_doc["groups"]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise ValueError("Provide at least 1 unseen seed (e.g. 920301,920302)")

    base_group = _detect_base_group(run, args.base_group)
    outfit_groups = [g for g in groups if g["group"] != base_group]
    manifest_path = run / "author-groups.json"
    ov_negs = override_negatives(read(manifest_path)) if manifest_path.is_file() else []
    teacher_neg = TEACHER_NEG + ((", " + ", ".join(ov_negs)) if ov_negs else "")

    teacher_rows = []
    cand_rows = []
    for g in outfit_groups:
        gi = g["group"]
        for si, seed in enumerate(seeds, 1):
            name = f"g{gi:02d}_s{si}"
            teacher_rows.append({
                "name": name,
                "group": gi,
                "seed": seed,
                "width": 768,
                "height": 1024,
                "prompt": f"{TEACHER_QUALITY}, {g['author_prompt']}, full body, standing, straight-on, simple background, grey background",
                "negative": teacher_neg,
            })
            # Layer 1 prompt ONLY (no artist tags!)
            cand_rows.append({
                "name": name,
                "group": gi,
                "seed": seed,
                "width": 768,
                "height": 1024,
                "prompt": f"{ANIMA_QUALITY}, {g['prompt']}, full body, standing, straight-on, simple background, grey background",
                "negative": ANIMA_NEG,
            })

    # Base / Appearance group: skip meaningless bare-outfit T|A; render 2 unseen cross-style outfits x 1 seed (Anima 0.8 only)
    base_rows = []
    if base_group is not None:
        bg = next(g for g in groups if g["group"] == base_group)
        for oi, (tag_name, outfit_prompt) in enumerate(BASE_UNSEEN_OUTFITS, 1):
            base_rows.append({
                "name": f"base_g{base_group:02d}_{tag_name}",
                "group": base_group,
                "seed": seeds[0] + 100 + oi,
                "width": 768,
                "height": 1024,
                "prompt": f"{ANIMA_QUALITY}, {bg['prompt']}, {outfit_prompt}, full body, standing, straight-on, simple background, grey background",
                "negative": ANIMA_NEG,
            })

    put(out / "teacher_plan.json", {
        "teacher": True,
        "checkpoint": cfg["teacher_checkpoint"],
        "lora": src["source"],
        "weight": 0.8,
        "steps": 24,
        "cfg": 4.5,
        "sampler": "euler_ancestral",
        "scheduler": "normal",
        "negative": teacher_neg,
        "rows": teacher_rows,
    })
    put(out / "cand_plan.json", {
        "teacher": False,
        "checkpoint": cfg["anima_unet"],
        "lora": str(weight),
        "weight": 0.8,
        "steps": 24,
        "cfg": 4.0,
        "sampler": "euler_ancestral",
        "scheduler": "simple",
        "negative": ANIMA_NEG,
        "rows": cand_rows + base_rows,
    })

    # Quick OOD check: up to 3 representative groups (first, middle, last)
    n = len(groups)
    if args.ood_groups:
        ood_ids = [int(x.strip()) for x in args.ood_groups.split(",") if x.strip()]
    elif n <= 3:
        ood_ids = list(range(1, n + 1))
    else:
        ood_ids = [1, (n + 1) // 2, n]

    ood_rows = []
    for idx, gi in enumerate(ood_ids, 1):
        g = groups[gi - 1]
        extra = f", {BASE_UNSEEN_OUTFITS[0][1]}" if gi == base_group else ""
        ood_rows.append({
            "name": f"ood_g{gi:02d}",
            "group": gi,
            "seed": seeds[0] + 200 + idx,
            "width": 768,
            "height": 1024,
            "prompt": f"{ANIMA_QUALITY}, {g['prompt']}{extra}, upper body, holding book, bookstore, wooden shelves, warm indoor lighting, depth of field",
            "negative": ANIMA_NEG,
        })
    put(out / "ood_plan.json", {
        "teacher": False,
        "checkpoint": cfg["anima_unet"],
        "lora": str(weight),
        "weight": 0.8,
        "steps": 24,
        "cfg": 4.0,
        "sampler": "euler_ancestral",
        "scheduler": "simple",
        "negative": ANIMA_NEG,
        "rows": ood_rows,
    })
    put(out / "eval_meta.json", {
        "run": str(run),
        "weight": str(weight),
        "groups": n,
        "base_group": base_group,
        "outfit_groups": [g["group"] for g in outfit_groups],
        "base_rows": [r["name"] for r in base_rows],
        "seeds": seeds,
        "ood_groups": ood_ids,
    })
    total = len(teacher_rows) + len(cand_rows) + len(base_rows) + len(ood_rows)
    print(
        f"Planned minimal eval in {out}: {len(teacher_rows)} teacher + {len(cand_rows)} anima outfit + "
        f"{len(base_rows)} base unseen-outfit + {len(ood_rows)} OOD = {total} images (all at 0.8)"
    )


def tile(path: Path, label: str, tw: int, th: int) -> Image.Image:
    im = Image.open(path).convert("RGB")
    im.thumbnail((tw, th), Image.Resampling.LANCZOS)
    cell = Image.new("RGB", (tw, th + 24), (242, 242, 242))
    cell.paste(im, ((tw - im.width) // 2, 24 + (th - im.height) // 2))
    ImageDraw.Draw(cell).text((6, 5), label, fill=(18, 18, 18))
    return cell


def cmd_sheet(args) -> None:
    ev = args.eval_dir.resolve()
    meta = read(ev / "eval_meta.json")
    outfit_groups = meta.get("outfit_groups") or list(range(1, meta["groups"] + 1))
    n_seeds = len(meta["seeds"])
    tw, th = args.tile_w, args.tile_h

    if outfit_groups:
        cols = n_seeds * 2
        sheet = Image.new("RGB", (cols * tw, len(outfit_groups) * (th + 24)), (230, 230, 230))
        for row_idx, gi in enumerate(outfit_groups):
            for si in range(1, n_seeds + 1):
                name = f"g{gi:02d}_s{si}.png"
                t_cell = tile(ev / "teacher" / name, f"G{gi:02d} T s{si}", tw, th)
                a_cell = tile(ev / "cand" / name, f"G{gi:02d} A s{si}", tw, th)
                y = row_idx * (th + 24)
                sheet.paste(t_cell, ((si - 1) * 2 * tw, y))
                sheet.paste(a_cell, (((si - 1) * 2 + 1) * tw, y))
        out_cmp = ev / "compare_all.jpg"
        sheet.save(out_cmp, quality=90)
        print(f"Saved {out_cmp} ({sheet.size[0]}x{sheet.size[1]})")

    # Combine Base unseen-outfit checks (if any) and OOD checks into compact horizontal sheets
    base_names = meta.get("base_rows") or []
    base_imgs = [ev / "cand" / f"{n}.png" for n in base_names if (ev / "cand" / f"{n}.png").is_file()]
    if base_imgs:
        bw, bh = 384, 512
        base_sheet = Image.new("RGB", (len(base_imgs) * bw, bh + 24), (230, 230, 230))
        for i, p in enumerate(base_imgs):
            base_sheet.paste(tile(p, p.stem, bw, bh), (i * bw, 0))
        out_base = ev / "base_unseen_check.jpg"
        base_sheet.save(out_base, quality=92)
        print(f"Saved {out_base} ({base_sheet.size[0]}x{base_sheet.size[1]})")

    ood_dir = ev / "ood"
    ood_imgs = sorted(ood_dir.glob("*.png"))
    if ood_imgs:
        ow, oh = 384, 512
        ood_sheet = Image.new("RGB", (len(ood_imgs) * ow, oh + 24), (230, 230, 230))
        for i, p in enumerate(ood_imgs):
            ood_sheet.paste(tile(p, p.stem, ow, oh), (i * ow, 0))
        out_ood = ev / "ood_check.jpg"
        ood_sheet.save(out_ood, quality=92)
        print(f"Saved {out_ood} ({ood_sheet.size[0]}x{ood_sheet.size[1]})")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("plan")
    p1.add_argument("run", type=Path)
    p1.add_argument("weight", type=Path)
    p1.add_argument("eval_dir", type=Path)
    p1.add_argument("--seeds", default="920301,920302")
    p1.add_argument("--ood-groups", default="")
    p1.add_argument("--base-group", type=int, default=None, help="Override detected base_index group (0 to disable)")
    p1.set_defaults(func=cmd_plan)

    p2 = sub.add_parser("sheet")
    p2.add_argument("eval_dir", type=Path)
    p2.add_argument("--tile-w", type=int, default=320)
    p2.add_argument("--tile-h", type=int, default=426)
    p2.set_defaults(func=cmd_sheet)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
