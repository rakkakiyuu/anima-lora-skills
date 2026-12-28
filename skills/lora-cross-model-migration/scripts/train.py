"""Cross-platform launcher for Pure DiT + Prodigy + multires_noise Anima LoRA training."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from training_plan import resolve_plan
from config import SKILL_ROOT, get_path, is_placeholder, load_config


def _bounded_int(lo: int, hi: int):
    def _parse(raw: str) -> int:
        val = int(raw)
        if not lo <= val <= hi:
            raise argparse.ArgumentTypeError(f"must be between {lo} and {hi}, got {val}")
        return val
    return _parse


def _resolve_python(cfg: dict) -> str:
    raw = str(cfg.get("python_train", "") or "").strip()
    if not raw or is_placeholder(raw):
        return sys.executable
    p = Path(raw).expanduser()
    if p.is_absolute() or os.sep in raw or "/" in raw:
        return str(p if p.is_absolute() else (SKILL_ROOT / p).resolve())
    return raw


def main() -> int:
    p = argparse.ArgumentParser(description="Train a Pure-DiT Prodigy Anima LoRA from a frozen run directory.")
    p.add_argument("run", type=Path, help="Frozen run directory produced by freeze_prodigy.py")
    p.add_argument("--name", default="anima_prodigy", help="Output LoRA base name (ASCII alnum/_/-)")
    p.add_argument("--plan-only", action="store_true", help="Print JSON without loading models or writing files")
    p.add_argument("--epochs", type=_bounded_int(0, 40), default=0, help="0 = automatic")
    p.add_argument("--dim", type=_bounded_int(0, 128), default=0, help="0 = automatic")
    p.add_argument("--alpha", type=_bounded_int(0, 128), default=0, help="0 = auto (dim // 2)")
    p.add_argument("--swap", type=_bounded_int(0, 28), default=16)
    p.add_argument("--config", type=Path, default=None, help="Optional explicit config.json path")
    p.add_argument("--allow-additional-run", action="store_true", help="Override the 3-run per-task budget guard")
    p.add_argument("--pause-for-review", action="store_true", help="Wait after intermediate saves, retaining VRAM")
    a = p.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.name):
        raise ValueError(f"Invalid --name {a.name!r}; use only ASCII letters, digits, '_' and '-'.")

    root = a.run.resolve(strict=True)
    if not (root / "dataset.toml").is_file():
        raise FileNotFoundError(f"Missing dataset.toml in {root}; run freeze_prodigy.py first.")

    try:
        plan = resolve_plan(root, a.epochs, a.dim, a.alpha)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    plan["pause_for_review"] = a.pause_for_review
    if a.plan_only:
        print(json.dumps(plan))
        return 0
    for warning in plan["warnings"]:
        print("WARNING:", warning, file=sys.stderr)
    if not plan["teacher_admitted"]:
        p.error("Missing transfer_review. Review all groups before training.")
    if plan["blocked"]:
        p.error("Review small quota and specify --epochs before training.")
    num_groups, img_count = plan["groups"], plan["images"]
    dim, alpha, epochs = plan["dim"], plan["alpha"], plan["epochs"]

    out_weight = root / "weights" / f"{a.name}.safetensors"
    if out_weight.exists():
        raise FileExistsError(f"Output weight already exists: {out_weight}")

    job_root = root.parent
    prior = [
        d for d in job_root.iterdir()
        if d.is_dir()
        and (d / "ledger.json").is_file()
        and (d / "weights").is_dir()
        and any((d / "weights").glob("*.safetensors"))
    ]
    if len(prior) >= 3 and not a.allow_additional_run:
        raise RuntimeError(
            f"Training budget reached (3 prior runs in {job_root}). Pass --allow-additional-run only if explicitly justified."
        )

    cfg = load_config(a.config)
    sd_scripts = get_path(cfg, "sd_scripts_dir", required=True)
    extra_site = get_path(cfg, "extra_site_dir", required=False)
    models_dir = get_path(cfg, "models_dir", required=True)
    py = _resolve_python(cfg)
    anima_unet = str(cfg.get("anima_unet") or "anima-base-v1.0.safetensors")
    anima_clip = str(cfg.get("anima_clip") or "qwen_3_06b_base.safetensors")
    anima_vae = str(cfg.get("anima_vae") or "qwen_image_vae.safetensors")

    save_every = plan["save_every"]

    (root / "weights").mkdir(parents=True, exist_ok=True)
    (root / "tmp").mkdir(parents=True, exist_ok=True)

    trainer = Path(__file__).resolve().with_name("entry.py")
    py_paths = [str(p) for p in (extra_site, sd_scripts) if p]

    env = dict(os.environ)
    if a.config is not None:
        env["MIGRATION_CONFIG"] = str(a.config.resolve())
    elif not env.get("MIGRATION_CONFIG") and (SKILL_ROOT / "config.json").is_file():
        env["MIGRATION_CONFIG"] = str((SKILL_ROOT / "config.json").resolve())
    env.update(
        {
            "MIGRATION_REVIEW_PAUSE": "1" if a.pause_for_review else "0",
            "MIGRATION_DATASET": str(root / "dataset"),
            "HF_HUB_OFFLINE": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TEMP": str(root / "tmp"),
            "TMP": str(root / "tmp"),
            "PYTHONPATH": os.pathsep.join(py_paths),
            "OMP_NUM_THREADS": "1",
            "ACCELERATE_MIXED_PRECISION": "bf16",
        }
    )

    mode_meta = {
        "python": py,
        "recipe": "pure_dit_prodigy_mres",
        **plan,
        "swap": a.swap,
        "multires_noise_iterations": 6,
        "multires_noise_discount": 0.3,
        "noise_offset": 0.03,
        "name": a.name,
    }
    (root / "training-mode.json").write_text(json.dumps(mode_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    train_args = [
        "--pretrained_model_name_or_path", str(models_dir / "diffusion_models" / anima_unet),
        "--qwen3", str(models_dir / "text_encoders" / anima_clip),
        "--vae", str(models_dir / "vae" / anima_vae),
        "--dataset_config", str(root / "dataset.toml"),
        "--output_dir", str(root / "weights"),
        "--output_name", a.name,
        "--save_model_as", "safetensors",
        "--network_module", "networks.lora_anima",
        "--network_dim", str(dim),
        "--network_alpha", str(alpha),
        "--network_train_unet_only",
        "--cache_text_encoder_outputs",
        "--cache_text_encoder_outputs_to_disk",
        "--optimizer_type", "Prodigy",
        "--optimizer_args", "decouple=True", "weight_decay=0.01", "d_coef=2.0", "use_bias_correction=True", "safeguard_warmup=True", "betas=0.9,0.99",
        "--learning_rate", "1.0",
        "--lr_scheduler", plan["scheduler"],
        "--timestep_sampling", "sigmoid",
        "--multires_noise_iterations", "6",
        "--multires_noise_discount", "0.3",
        "--noise_offset", "0.03",
        "--max_train_epochs", str(epochs),
        "--train_batch_size", "1",
        "--gradient_accumulation_steps", "1",
        "--save_every_n_epochs", str(save_every),
        "--mixed_precision", "bf16",
        "--save_precision", "bf16",
        "--gradient_checkpointing",
        "--blocks_to_swap", str(a.swap),
        "--cache_latents",
        "--cache_latents_to_disk",
        "--vae_chunk_size", "64",
        "--vae_disable_cache",
        "--qwen_image_vae_2d",
        "--seed", "22771",
        "--max_data_loader_n_workers", "0",
        "--sdpa",
    ]
    (root / f"{a.name}-args.json").write_text(json.dumps(train_args, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"Starting Pure-DiT Prodigy + multires(6/0.3) + noise_offset(0.03): "
        f"{num_groups} groups, {img_count} images x {epochs} epochs = {img_count * epochs} steps "
        f"(dim={dim} alpha={alpha})",
        flush=True,
    )

    log_path = root / f"{a.name}.log"
    with log_path.open("wb") as log:
        proc = subprocess.run(
            [py, "-B", "-u", str(trainer), *train_args],
            cwd=sd_scripts,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    for line in lines[-12:]:
        print(line.encode(enc, errors="replace").decode(enc, errors="replace"))
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
