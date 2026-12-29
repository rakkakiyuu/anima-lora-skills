"""Lean 3-probe visual evaluator for SDXL/Illustrious and Anima style LoRAs.

Defaults to 3 probes across Base (0.0) vs configurable LoRA weights (default 0.7, 0.8):
  1. front_style  - Front upper-body portrait (style fidelity, lineart vs impasto drift, stray bubbles)
  2. from_behind  - Back-view camera angle (viewpoint / geometry preservation)
  3. outfit_ood   - Neutral cross-domain outfit (clothing / accessory prior leakage)

Launches an isolated, read-only-safe temporary ComfyUI instance (--disable-all-custom-nodes,
isolated user/input/output/temp directories, --extra-model-paths-config for the LoRA folder)
and outputs a bounded JPEG grid (<=1200 px, <=400 KB) for safe visual review.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

from PIL import Image, ImageDraw

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from comfy_client import ComfyBackend, ComfyError, Lora, txt2img
from config import get_path, load_config
from safe_sheets import _save_bounded

PROBES = [
    (
        "front_style",
        "1girl, solo, upper body, brown short hair, green eyes, gentle smile, casual knit cardigan, soft daylight, simple indoor background",
    ),
    (
        "from_behind",
        "1girl, solo, from behind, back view, looking away, long black hair, ponytail, standing on a pedestrian bridge, sunset sky, wide shot",
    ),
    (
        "outfit_ood",
        "1girl, solo, cowboy shot, silver hair, amber eyes, white button-up shirt, pleated plaid skirt, leather satchel, autumn park walkway",
    ),
]

DEFAULT_NEGATIVE = "lowres, bad anatomy, bad hands, blurry, worst quality, low quality, text, watermark, speech bubble"


@contextlib.contextmanager
def _isolated_comfy(out_dir: Path, extra_loras_dir: Path, port: int, cfg: dict):
    comfy_dir = get_path(cfg, "comfyui_dir", required=True)
    comfy_py = get_path(cfg, "comfyui_python", required=True)
    assert comfy_dir is not None and comfy_py is not None

    backend = ComfyBackend(port=port)
    try:
        backend.status()
    except ComfyError:
        pass
    else:
        raise RuntimeError(f"Port {port} is already occupied; refusing to reuse another ComfyUI server.")

    state = out_dir / "_comfy_runtime"
    for d in ("user", "input", "images", "cache"):
        (state / d).mkdir(parents=True, exist_ok=True)

    extra_yaml = state / "extra.yaml"
    extra_yaml.write_text(
        "style_eval:\n  loras: " + json.dumps(str(extra_loras_dir.resolve().as_posix())) + "\n",
        encoding="utf-8",
    )

    cmd = [
        str(comfy_py), "-B", "-s", str(comfy_dir / "main.py"),
        "--listen", "127.0.0.1", "--port", str(port),
        "--disable-all-custom-nodes", "--disable-auto-launch",
        "--extra-model-paths-config", str(extra_yaml),
        "--user-directory", str((state / "user").resolve()),
        "--input-directory", str((state / "input").resolve()),
        "--output-directory", str((state / "images").resolve()),
        "--temp-directory", str((state / "cache").resolve()),
    ]
    env = dict(
        os.environ,
        TEMP=str((state / "cache").resolve()),
        TMP=str((state / "cache").resolve()),
        HF_HUB_OFFLINE="1",
        PYTHONPATH="",
        PYTHONDONTWRITEBYTECODE="1",
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    log_path = out_dir / "comfy.log"
    with log_path.open("wb") as log:
        proc = subprocess.Popen(cmd, cwd=str(comfy_dir), stdout=log, stderr=subprocess.STDOUT, creationflags=creationflags, env=env)
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
                    raise RuntimeError("ComfyUI exited during startup:\n" + "\n".join(tail))
                try:
                    backend.status()
                    break
                except ComfyError:
                    time.sleep(1.0)
            else:
                raise TimeoutError(f"ComfyUI failed to become ready on port {port} within 120s (check {log_path})")
            yield backend
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()


def _stitch_bounded_jpeg(cells: list[tuple[Image.Image, str]], cols: int, out_path: Path, max_kb: int = 400) -> None:
    cell_w, cell_h, pad, lh = 320, 420, 10, 24
    rows = (len(cells) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell_w + (cols + 1) * pad, rows * (cell_h + lh) + (rows + 1) * pad), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, (im, label) in enumerate(cells):
        r, c = divmod(idx, cols)
        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (cell_h + lh + pad)
        thumb = im.convert("RGB")
        thumb.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
        canvas.paste(thumb, (x0 + (cell_w - thumb.width) // 2, y0 + (cell_h - thumb.height) // 2))
        draw.text((x0 + 4, y0 + cell_h + 4), label[:42], fill=(235, 235, 240))
    _save_bounded(canvas, out_path, max_kb * 1000)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run lean 3-probe visual evaluation (front_style / from_behind / outfit_ood).")
    ap.add_argument("--arch", choices=("anima", "sdxl"), required=True)
    ap.add_argument("--lora", type=Path, required=True, help="Trained .safetensors LoRA path")
    ap.add_argument("--trigger", required=True, help="Style trigger word")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for renders and eval_grid.jpg")
    ap.add_argument("--weights", default="0.0,0.7,0.8", help="Comma-separated weights to compare (default: 0.0,0.7,0.8)")
    ap.add_argument("--seed", type=int, default=4201)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=1152)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--checkpoint", default="", help="Optional checkpoint override")
    ap.add_argument("--probes", type=Path, help="JSON object mapping safe probe names to prompts")
    ap.add_argument("--references", type=Path, help="Directory of held-out originals named <probe>.png or .jpg")
    ap.add_argument("--dry-run", action="store_true", help="Print the evaluation plan without starting ComfyUI")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    weights = [float(x.strip()) for x in args.weights.split(",") if x.strip()]
    ckpt = args.checkpoint or (cfg["anima_unet"] if args.arch == "anima" else cfg["sdxl_checkpoint"])

    probes = dict(PROBES)
    if args.probes:
        probes = json.loads(args.probes.read_text(encoding="utf-8-sig"))
    if not isinstance(probes, dict) or not probes or any(
        not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", key) or not isinstance(value, str) or not value.strip()
        for key, value in probes.items()
    ) or len({key.lower() for key in probes}) != len(probes):
        ap.error("Invalid probe names or prompts")
    if not weights or any(not 0 <= w < float("inf") for w in weights) or len({f"{w:.2f}" for w in weights}) != len(weights):
        ap.error("Require distinct nonnegative weights at two-decimal precision")
    references = {}
    if args.references:
        for key in probes:
            matches = [args.references / (key + ext) for ext in (".png", ".jpg", ".jpeg")]
            paths = [path for path in matches if path.is_file()]
            if len(paths) != 1:
                ap.error(f"Expected exactly one reference for {key}")
            with Image.open(paths[0]) as ref:
                ref.verify()
            references[key] = str(paths[0].resolve())
    plan = [
        {"probe": pname, "checkpoint": ckpt, "steps": args.steps, "cfg": args.cfg,
         "reference": references.get(pname), "weight": w, "seed": args.seed + i, "prompt": (f"{args.trigger}, {ptxt}" if w > 0 else ptxt)}
        for i, (pname, ptxt) in enumerate(probes.items())
        for w in weights
    ]
    if args.dry_run:
        print(f"{len(probes)}-Probe Eval Plan ({args.arch}, ckpt={ckpt}, lora={args.lora.name}, total={len(plan)} renders):")
        for key, path in references.items():
            print(f"  Reference {key}: {path}")
        for item in plan:
            print(f"  [{item['probe']:11s}] w={item['weight']:.2f} seed={item['seed']} -> {item['prompt'][:80]}...")
        return 0

    lora_src = args.lora.resolve(strict=True)
    weight_sha = hashlib.sha256(lora_src.read_bytes()).hexdigest()
    for item in plan:
        ref = item["reference"]
        item.update(arch=args.arch, width=args.width, height=args.height, negative=DEFAULT_NEGATIVE,
                    lora_sha256=weight_sha,
                    reference_sha256=hashlib.sha256(Path(ref).read_bytes()).hexdigest() if ref else None)
        if ref and item["weight"]:
            item["checks"] = dict.fromkeys(("style","control","pollution","integrity"), "unknown")
    port = int(cfg.get("comfyui_port", 18282))
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with _isolated_comfy(out_dir, lora_src.parent, port, cfg) as backend:
        cells: list[tuple[Image.Image, str]] = []
        client_id = uuid.uuid4().hex
        for idx, item in enumerate(plan):
            if references and idx % len(weights) == 0:
                with Image.open(item["reference"]) as ref:
                    cells.append((ref.convert("RGB"), f"{item['probe']} | original"))
            w = item["weight"]
            loras = (Lora(lora_src.name, strength_model=w, strength_clip=w),) if w > 0 else ()
            graph, save_node = txt2img(
                architecture=args.arch,
                checkpoint=ckpt,
                prompt=item["prompt"],
                negative=DEFAULT_NEGATIVE,
                width=args.width,
                height=args.height,
                seed=item["seed"],
                steps=args.steps,
                cfg=args.cfg,
                loras=loras,
                anima_clip=cfg["anima_clip"],
                anima_vae=cfg["anima_vae"],
            )
            pid = backend.submit(graph, client_id)
            img_bytes = backend.wait_image(pid, save_node)
            fname = f"{item['probe']}_w{w:.2f}.png"
            (out_dir / fname).write_bytes(img_bytes)
            item.update(image=fname, sha256=hashlib.sha256(img_bytes).hexdigest())
            im = Image.open(io.BytesIO(img_bytes))
            im.load()
            cells.append((im, f"{item['probe']} | w={w:.2f}"))
        grid_path = out_dir / "eval_grid.jpg"
        _stitch_bounded_jpeg(cells, cols=len(weights) + int(bool(references)), out_path=grid_path)
        (out_dir / "eval_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved bounded evaluation grid: {grid_path} ({grid_path.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
