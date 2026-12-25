"""Read-only preflight check for Anima Prodigy training, ComfyUI models, & offline WD14 tagging."""
from __future__ import annotations

import importlib.metadata as md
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


def _check_venv_modules(py_exec: str, modules: list[tuple[str, str]]) -> None:
    probe = (
        "import importlib.util, sys\n"
        "missing = []\n"
        "for mod, label in (x.split(':', 1) for x in sys.argv[1:]):\n"
        "    if importlib.util.find_spec(mod) is None:\n"
        "        missing.append(label)\n"
        "    else:\n"
        "        print(f'  [venv] {label} OK')\n"
        "if missing:\n"
        "    sys.exit('missing in python_venv: ' + ', '.join(missing))\n"
    )
    args = [f"{mod}:{label}" for mod, label in modules]
    res = subprocess.run([py_exec, "-B", "-c", probe, *args], capture_output=True, text=True)
    if res.stdout:
        print(res.stdout.rstrip(), flush=True)
    if res.returncode != 0:
        msg = (res.stderr or res.stdout or f"exit {res.returncode}").strip()
        raise RuntimeError(msg)


def main() -> None:
    cfg = load_config()
    repo = get_path(cfg, "sd_scripts_dir", required=True)
    extra_site = get_path(cfg, "extra_site_dir", required=False)
    wd14_dir = get_path(cfg, "wd14_models_dir", required=True)
    comfy_dir = get_path(cfg, "comfyui_dir", required=True)
    models_dir = get_path(cfg, "models_dir", required=True)

    for p in (extra_site, repo):
        if p and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    os.environ["HF_HUB_OFFLINE"] = "1"

    for label in ("python_train", "python_venv", "comfyui_python"):
        _check_executable(label, str(cfg.get(label, "")))

    for name in ["accelerate", "diffusers", "prodigyopt", "transformers", "torch"]:
        dist = md.distribution(name)
        if not dist.version:
            raise RuntimeError(f"{name}: version unavailable")
        print(f"{name} {dist.version}", flush=True)

    _check_venv_modules(
        str(cfg["python_venv"]),
        [("PIL", "Pillow"), ("numpy", "numpy"), ("onnxruntime", "onnxruntime / onnxruntime-gpu")],
    )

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

    import accelerate  # noqa: F401
    import prodigyopt  # noqa: F401

    print("preflight OK (Pure DiT + Prodigy + Teacher/Anima models + offline WD14 + ComfyUI ready)")


if __name__ == "__main__":
    main()
