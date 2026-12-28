"""Render any plan JSON using an isolated temporary ComfyUI instance (per-row negative, SHA-256 resume, auto-shutdown)."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from PIL import Image

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from comfy_client import ComfyBackend, ComfyError, Lora, txt2img
from config import get_path, load_config


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def atomic_write(target: Path, data: bytes) -> None:
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.part")
    tmp.write_bytes(data)
    os.replace(tmp, target)


@contextlib.contextmanager
def comfy_server(folder: Path, extra_loras: Path | None, port: int, cfg: dict):
    comfy_dir = get_path(cfg, "comfyui_dir", required=True)
    comfy_py = get_path(cfg, "comfyui_python", required=True)

    client = ComfyBackend(port)
    try:
        client.status()
    except ComfyError:
        pass
    else:
        raise RuntimeError(f"port {port} occupied; refuse to reuse another server")

    state = folder / "runtime"
    for d in ("user", "input", "images", "cache"):
        (state / d).mkdir(parents=True, exist_ok=True)

    cmd = [
        str(comfy_py),
        "-B", "-s", str(comfy_dir / "main.py"),
        "--listen", "127.0.0.1", "--port", str(port),
        "--disable-all-custom-nodes", "--disable-auto-launch",
    ]
    if extra_loras is not None:
        extra_cfg = state / "extra.yaml"
        extra_cfg.write_text(
            "migration:\n  loras: " + json.dumps(str(extra_loras.resolve().as_posix())) + "\n",
            encoding="utf-8",
        )
        cmd += ["--extra-model-paths-config", str(extra_cfg)]
    for flag, key in [("user", "user"), ("input", "input"), ("output", "images"), ("temp", "cache")]:
        cmd += ["--" + flag + "-directory", str((state / key).resolve())]

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with (folder / "comfy.log").open("ab") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=comfy_dir,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
            env=dict(
                os.environ,
                TEMP=str((state / "cache").resolve()),
                TMP=str((state / "cache").resolve()),
                HF_HUB_OFFLINE="1",
                PYTHONPATH="",
                PYTHONDONTWRITEBYTECODE="1",
            ),
        )
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError("ComfyUI server failed; inspect comfy.log")
                try:
                    client.status()
                    break
                except ComfyError:
                    time.sleep(1)
            else:
                raise TimeoutError("ComfyUI server startup timeout")
            yield client
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)


def render_plan(plan_path: Path, out_dir: Path, port: int) -> None:
    app_cfg = load_config()
    models_dir = get_path(app_cfg, "models_dir", required=True)
    cfg = json.loads(plan_path.read_bytes())
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    teacher = bool(cfg.get("teacher", False))
    model = cfg.get("checkpoint") or (
        app_cfg["teacher_checkpoint"] if teacher else app_cfg["anima_unet"]
    )
    lora_path = Path(cfg["lora"]).resolve(strict=True) if cfg.get("lora") else None
    if lora_path and lora_path.suffix != ".safetensors":
        raise ValueError(f"Unsupported LoRA file: {lora_path}")
    lora_sha = sha256_bytes(lora_path.read_bytes()) if lora_path else None

    allow_custom = bool(cfg.get("allow_custom_weight", False))
    w = float(cfg.get("weight", 0.8))
    if lora_path and not allow_custom and w != 0.8:
        raise ValueError("character LoRA weight must be fixed at 0.8 (set allow_custom_weight=true to override)")

    adapters = (Lora(lora_path.name, w, w),) if lora_path else ()
    if cfg.get("style"):
        style_name = str(cfg["style"])
        style_file = models_dir / "loras" / style_name
        if not style_file.is_file():
            raise FileNotFoundError(f"Style LoRA not found in {models_dir / 'loras'}: {style_name}")
        sw = float(cfg.get("style_weight", 0.8))
        adapters += (Lora(style_name, sw, sw),)

    extra_dir = None
    if lora_path is not None:
        default_lora = models_dir / "loras" / lora_path.name
        if default_lora.exists():
            if not default_lora.samefile(lora_path):
                raise ValueError(
                    f"Ambiguous LoRA filename: {lora_path.name} already exists in {default_lora.parent} "
                    f"as a different file; rename it or reference the installed copy to avoid silent mismatch."
                )
        else:
            extra_dir = lora_path.parent

    default_neg = cfg.get("negative", "")
    steps = int(cfg.get("steps", 24))
    cfg_scale = float(cfg.get("cfg", 4.5 if teacher else 4.0))
    sampler = cfg.get("sampler", "euler_ancestral")
    scheduler = cfg.get("scheduler", "normal" if teacher else "simple")

    rows = cfg["rows"]
    done = 0
    t0 = time.monotonic()
    with contextlib.ExitStack() as stack:
        client = None
        for r in rows:
            name = r["name"]
            seed = int(r["seed"])
            prompt = r["prompt"]
            neg = r.get("negative", default_neg)
            width = int(r.get("width", cfg.get("width", 768)))
            height = int(r.get("height", cfg.get("height", 1024)))
            img_path = out_dir / f"{name}.png"
            rec_path = out_dir / f"{name}.json"

            row_loras = adapters
            if "weight" in r and lora_path is not None:
                rw = float(r["weight"])
                if not allow_custom and rw != 0.8:
                    raise ValueError(
                        f"Row '{name}' specifies custom weight={rw}; set allow_custom_weight=true in plan to allow."
                    )
                row_loras = (Lora(lora_path.name, rw, rw),) + adapters[1:]

            graph, node = txt2img(
                architecture="sdxl" if teacher else "anima",
                checkpoint=model,
                prompt=prompt,
                negative=neg,
                width=width,
                height=height,
                seed=seed,
                steps=steps,
                cfg=cfg_scale,
                sampler=sampler,
                scheduler=scheduler,
                loras=row_loras,
                anima_clip=app_cfg["anima_clip"],
                anima_vae=app_cfg["anima_vae"],
                anima_prefix=app_cfg.get("anima_prompt_prefix", ""),
            )

            if img_path.exists() and rec_path.exists():
                saved = json.loads(rec_path.read_bytes())
                if (saved.get("lora_sha256") == lora_sha and saved.get("graph") == graph
                        and saved.get("sha256") == sha256_bytes(img_path.read_bytes())):
                    done += 1
                    continue

            if client is None:
                client = stack.enter_context(comfy_server(out_dir, extra_dir, port, app_cfg))
            job_id = client.submit(graph, client_id=uuid.uuid4().hex)
            data = client.wait_image(job_id, node, timeout=420)
            with Image.open(io.BytesIO(data)) as im:
                if im.format != "PNG" or im.size != (width, height):
                    raise ValueError(f"bad output for {name}: {im.format} {im.size}")
                im.verify()
            atomic_write(img_path, data)
            rec = {
                "name": name,
                "seed": seed,
                "prompt": prompt,
                "negative": neg,
                "width": width,
                "height": height,
                "lora_sha256": lora_sha,
                "sha256": sha256_bytes(data),
                "graph": graph,
            }
            atomic_write(rec_path, json.dumps(rec, ensure_ascii=False, indent=2).encode("utf-8"))
            done += 1
            print(f"[{done}/{len(rows)}] {name} ({width}x{height}) {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    default_port = int(load_config().get("comfyui_port", 18281))
    p = argparse.ArgumentParser()
    p.add_argument("plan", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--port", type=int, default=default_port)
    a = p.parse_args()
    render_plan(a.plan, a.out, a.port)
