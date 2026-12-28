"""Portable configuration loader for style-lora-training.

Resolution order (highest priority first):
1. Environment variables prefixed with STYLE_LORA_ (e.g. STYLE_LORA_SD_SCRIPTS_DIR)
2. Local config.json in the repo root (or path given by STYLE_LORA_CONFIG)
3. Non-placeholder defaults from config.example.json and derived fallbacks
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parent.parent

ENV_MAP = {
    "comfyui_dir": "STYLE_LORA_COMFYUI_DIR",
    "comfyui_python": "STYLE_LORA_COMFYUI_PYTHON",
    "models_dir": "STYLE_LORA_MODELS_DIR",
    "sd_scripts_dir": "STYLE_LORA_SD_SCRIPTS_DIR",
    "extra_site_dir": "STYLE_LORA_EXTRA_SITE_DIR",
    "python_sdxl": "STYLE_LORA_PYTHON_SDXL",
    "python_anima": "STYLE_LORA_PYTHON_ANIMA",
    "work_root": "STYLE_LORA_WORK_ROOT",
    "sdxl_checkpoint": "STYLE_LORA_SDXL_CHECKPOINT",
    "anima_unet": "STYLE_LORA_ANIMA_UNET",
    "anima_clip": "STYLE_LORA_ANIMA_CLIP",
    "anima_vae": "STYLE_LORA_ANIMA_VAE",
    "comfyui_port": "STYLE_LORA_COMFYUI_PORT",
}

PATH_KEYS = frozenset({
    "comfyui_dir",
    "comfyui_python",
    "models_dir",
    "sd_scripts_dir",
    "extra_site_dir",
    "python_sdxl",
    "python_anima",
    "work_root",
})


def is_placeholder(value: object) -> bool:
    return isinstance(value, str) and value.strip().startswith("/path/to/")


def _clean_update(dst: dict, src: dict) -> None:
    for key, val in src.items():
        if key in PATH_KEYS and (val is None or str(val).strip() == "" or is_placeholder(val)):
            continue
        dst[key] = val


def load_config(config_path: str | Path | None = None) -> dict:
    cfg: dict = {
        "work_root": "./work",
        "sdxl_checkpoint": "NoobAI-XL-v1.1.safetensors",
        "anima_unet": "anima-base-v1.0.safetensors",
        "anima_clip": "qwen_3_06b_base.safetensors",
        "anima_vae": "qwen_image_vae.safetensors",
        "comfyui_port": 18282,
    }

    example = SKILL_ROOT / "config.example.json"
    if example.exists():
        _clean_update(cfg, json.loads(example.read_text(encoding="utf-8-sig")))

    # Optional shared monorepo root config.json (when installed under <repo>/skills/<skill>)
    if not config_path and not os.environ.get("STYLE_LORA_CONFIG"):
        marker = SKILL_ROOT / ".shared-config"
        shared_cfg = SKILL_ROOT.parent.parent / "config.json"
        if marker.is_file():
            shared_cfg = Path(marker.read_text(encoding="utf-8-sig").strip())
            if not shared_cfg.is_absolute() or not shared_cfg.is_file():
                raise FileNotFoundError(f"Shared config moved. Update {marker} or set an explicit config.")
        if (marker.is_file() or SKILL_ROOT.parent.name == "skills") and shared_cfg.is_file():
            _clean_update(cfg, json.loads(shared_cfg.read_text(encoding="utf-8-sig")))

    explicit = config_path or os.environ.get("STYLE_LORA_CONFIG")
    cfg_path = Path(explicit) if explicit else (SKILL_ROOT / "config.json")
    if explicit and not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    if cfg_path.exists():
        _clean_update(cfg, json.loads(cfg_path.read_text(encoding="utf-8-sig")))

    for key, env_key in ENV_MAP.items():
        val = os.environ.get(env_key)
        if val is not None and val.strip() != "":
            cfg[key] = int(val) if key == "comfyui_port" else val.strip()

    comfy_dir = get_path(cfg, "comfyui_dir", required=False)
    if comfy_dir and not get_path(cfg, "models_dir", required=False):
        cfg["models_dir"] = str(comfy_dir / "models")
    if not get_path(cfg, "python_anima", required=False) and get_path(cfg, "python_train", required=False):
        cfg["python_anima"] = str(get_path(cfg, "python_train", required=False))
    if not get_path(cfg, "python_sdxl", required=False):
        cfg["python_sdxl"] = str(get_path(cfg, "python_anima", required=False) or sys.executable)
    if not get_path(cfg, "python_anima", required=False):
        cfg["python_anima"] = cfg["python_sdxl"]
    if not get_path(cfg, "comfyui_python", required=False):
        cfg["comfyui_python"] = cfg["python_anima"]
    return cfg


def get_path(cfg: dict, key: str, *, required: bool = False) -> Path | None:
    raw = str(cfg.get(key, "") or "").strip()
    if not raw or is_placeholder(raw):
        if required:
            raise RuntimeError(
                f"Missing configuration for '{key}'. Copy config.example.json to config.json "
                f"or set {ENV_MAP.get(key, key)}."
            )
        return None
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = (SKILL_ROOT / p).resolve()
    return p


def resolve_model(models_dir: Path, subdir: str, name_or_path: str) -> Path:
    p = Path(name_or_path).expanduser()
    if p.is_file():
        return p.resolve()
    cand = models_dir / subdir / name_or_path
    if cand.is_file():
        return cand.resolve()
    # Recursive fallback under models/<subdir>
    sub = models_dir / subdir
    if sub.is_dir():
        for match in sub.rglob(Path(name_or_path).name):
            if match.is_file():
                return match.resolve()
    return cand


if __name__ == "__main__":
    print(json.dumps(load_config(), ensure_ascii=False, indent=2))
