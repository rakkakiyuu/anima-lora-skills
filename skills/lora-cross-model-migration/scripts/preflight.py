"""Read-only preflight check for Anima Prodigy training, ComfyUI models, & offline WD14 tagging."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from config import get_path, load_config


def _check_executable(label: str, raw: str) -> None:
    if not raw:
        raise RuntimeError(f"missing executable config: {label}")
    p = Path(raw)
    if p.is_absolute() or os.sep in raw or "/" in raw:
        if not p.exists():
            raise RuntimeError(f"missing {label}: {p}")
    elif shutil.which(raw) is None:
        raise RuntimeError(f"{label} not found on PATH: {raw}")


def check_modules(executable, modules, paths=()):
    probe = """
import importlib.util, sys
sys.path[:0] = sys.argv[2:]
missing = [name for name in sys.argv[1].split(",") if importlib.util.find_spec(name) is None]
if missing:
    sys.exit("missing modules: " + ", ".join(missing))
"""
    result = subprocess.run(
        [str(executable), "-B", "-c", probe, ",".join(modules), *[str(p) for p in paths if p]],
        capture_output=True, text=True, timeout=45,
    )
    if result.returncode:
        raise RuntimeError(f"{executable}: {result.stderr.strip() or result.returncode}")
    print(f"{executable}: located {', '.join(modules)}")


def main() -> None:
    cfg = load_config()
    repo = get_path(cfg, "sd_scripts_dir", required=True)
    extra_site = get_path(cfg, "extra_site_dir", required=False)
    wd14_dir = get_path(cfg, "wd14_models_dir", required=True)
    comfy_dir = get_path(cfg, "comfyui_dir", required=True)
    models_dir = get_path(cfg, "models_dir", required=True)

    for label in ("python_train", "python_venv", "comfyui_python"):
        _check_executable(label, str(cfg.get(label, "")))

    check_modules(cfg["python_train"], ["accelerate", "diffusers", "prodigyopt", "transformers",
                                        "torch", "safetensors", "tokenizers"], (extra_site, repo))
    check_modules(cfg["python_venv"], ["PIL", "numpy", "onnxruntime"])

    required_paths = [
        repo / "anima_train_network.py",
        repo / "finetune" / "tag_images_by_wd14_tagger.py",
        wd14_dir,
        comfy_dir / "main.py",
        models_dir / "checkpoints" / cfg["teacher_checkpoint"],
        models_dir / "diffusion_models" / cfg["anima_unet"],
        models_dir / "text_encoders" / cfg["anima_clip"],
        models_dir / "vae" / cfg["anima_vae"],
    ]
    for p in required_paths:
        if not p.exists():
            raise RuntimeError(f"missing required path: {p}")

    print("preflight OK (paths and module discovery only)")


if __name__ == "__main__":
    main()
