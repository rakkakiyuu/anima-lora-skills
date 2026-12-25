"""Environment, sd-scripts, and base-model preflight check for style-lora-training."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from config import get_path, load_config, resolve_model


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify paths and models for SDXL/Illustrious or Anima style LoRA training.")
    ap.add_argument("--arch", choices=("anima", "sdxl", "both"), default="both")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    errors: list[str] = []
    checks: list[tuple[str, str, bool]] = []

    def check(label: str, path: Path | None) -> None:
        ok = path is not None and path.exists()
        checks.append((label, str(path) if path else "<unset>", ok))
        if not ok:
            errors.append(f"{label}: missing ({path})")

    sd_scripts = get_path(cfg, "sd_scripts_dir", required=False)
    models_dir = get_path(cfg, "models_dir", required=False)
    comfy_dir = get_path(cfg, "comfyui_dir", required=False)
    check("sd_scripts_dir", sd_scripts)
    check("models_dir", models_dir)
    if comfy_dir:
        check("comfyui_main", comfy_dir / "main.py")

    if args.arch in ("anima", "both"):
        check("python_anima", get_path(cfg, "python_anima", required=False))
        if sd_scripts:
            check("anima_train_network.py", sd_scripts / "anima_train_network.py")
            check("networks/lora_anima.py", sd_scripts / "networks" / "lora_anima.py")
        if models_dir:
            check("anima_unet", resolve_model(models_dir, "diffusion_models", cfg["anima_unet"]))
            check("anima_clip", resolve_model(models_dir, "text_encoders", cfg["anima_clip"]))
            check("anima_vae", resolve_model(models_dir, "vae", cfg["anima_vae"]))

    if args.arch in ("sdxl", "both"):
        check("python_sdxl", get_path(cfg, "python_sdxl", required=False))
        if sd_scripts:
            check("sdxl_train_network.py", sd_scripts / "sdxl_train_network.py")
            check("networks/lora.py", sd_scripts / "networks" / "lora.py")
        if models_dir:
            check("sdxl_checkpoint", resolve_model(models_dir, "checkpoints", cfg["sdxl_checkpoint"]))

    for label, pstr, ok in checks:
        mark = "OK  " if ok else "MISS"
        print(f"  [{mark}] {label:24s} {pstr}")

    if errors:
        print(f"\npreflight FAILED ({len(errors)} missing)", file=sys.stderr)
        return 1
    print("\npreflight OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
