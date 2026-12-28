"""Unified configuration loader for lora-cross-model-migration.

Resolution order (highest priority first):
1. Environment variables prefixed with MIGRATION_ (e.g. MIGRATION_COMFYUI_DIR)
2. Local config.json in the skill root (or path given by MIGRATION_CONFIG)
3. Non-placeholder defaults from config.example.json and derived fallbacks
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parent.parent

ENV_MAP = {
    "comfyui_dir": "MIGRATION_COMFYUI_DIR",
    "comfyui_python": "MIGRATION_COMFYUI_PYTHON",
    "models_dir": "MIGRATION_MODELS_DIR",
    "sd_scripts_dir": "MIGRATION_SD_SCRIPTS_DIR",
    "extra_site_dir": "MIGRATION_EXTRA_SITE_DIR",
    "python_venv": "MIGRATION_PYTHON_VENV",
    "python_train": "MIGRATION_PYTHON_TRAIN",
    "wd14_models_dir": "MIGRATION_WD14_MODELS_DIR",
    "work_root": "MIGRATION_WORK_ROOT",
    "teacher_checkpoint": "MIGRATION_TEACHER_CHECKPOINT",
    "anima_unet": "MIGRATION_ANIMA_UNET",
    "anima_clip": "MIGRATION_ANIMA_CLIP",
    "anima_vae": "MIGRATION_ANIMA_VAE",
    "anima_prompt_prefix": "MIGRATION_ANIMA_PROMPT_PREFIX",
    "comfyui_port": "MIGRATION_COMFYUI_PORT",
}

PATH_KEYS = frozenset({
    "comfyui_dir",
    "comfyui_python",
    "models_dir",
    "sd_scripts_dir",
    "extra_site_dir",
    "python_venv",
    "python_train",
    "wd14_models_dir",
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
        "teacher_checkpoint": "WAI-Nsfw-Illustrious-17.safetensors",
        "anima_unet": "anima-base-v1.0.safetensors",
        "anima_clip": "qwen_3_06b_base.safetensors",
        "anima_vae": "qwen_image_vae.safetensors",
        "anima_prompt_prefix": "",
        "comfyui_port": 18281,
    }

    example = SKILL_ROOT / "config.example.json"
    if example.exists():
        _clean_update(cfg, json.loads(example.read_text(encoding="utf-8-sig")))

    # Optional shared monorepo root config.json (when installed under <repo>/skills/<skill>)
    if not config_path and not os.environ.get("MIGRATION_CONFIG"):
        marker = SKILL_ROOT / ".shared-config"
        shared_cfg = SKILL_ROOT.parent.parent / "config.json"
        if marker.is_file():
            shared_cfg = Path(marker.read_text(encoding="utf-8-sig").strip())
            if not shared_cfg.is_absolute() or not shared_cfg.is_file():
                raise FileNotFoundError(f"Shared config moved. Update {marker} or set an explicit config.")
        if (marker.is_file() or SKILL_ROOT.parent.name == "skills") and shared_cfg.is_file():
            _clean_update(cfg, json.loads(shared_cfg.read_text(encoding="utf-8-sig")))

    explicit = config_path or os.environ.get("MIGRATION_CONFIG")
    cfg_path = Path(explicit) if explicit else (SKILL_ROOT / "config.json")
    if explicit and not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    if cfg_path.exists():
        _clean_update(cfg, json.loads(cfg_path.read_text(encoding="utf-8-sig")))

    for key, env_key in ENV_MAP.items():
        val = os.environ.get(env_key)
        if val is not None and val.strip() != "":
            cfg[key] = int(val) if key == "comfyui_port" else val.strip()

    # Fill sensible derived defaults when omitted or left as placeholders
    comfy_dir = get_path(cfg, "comfyui_dir", required=False)
    if comfy_dir and not get_path(cfg, "models_dir", required=False):
        cfg["models_dir"] = str(comfy_dir / "models")
    if not get_path(cfg, "python_train", required=False) and get_path(cfg, "python_anima", required=False):
        cfg["python_train"] = str(get_path(cfg, "python_anima", required=False))
    if not get_path(cfg, "python_venv", required=False):
        cfg["python_venv"] = str(get_path(cfg, "python_train", required=False) or sys.executable)
    if not get_path(cfg, "python_train", required=False):
        cfg["python_train"] = cfg["python_venv"]
    if not get_path(cfg, "comfyui_python", required=False):
        cfg["comfyui_python"] = cfg["python_venv"]
    if not str(cfg.get("work_root", "") or "").strip():
        cfg["work_root"] = "./work"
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


if __name__ == "__main__":
    print(json.dumps(load_config(), ensure_ascii=False, indent=2))
