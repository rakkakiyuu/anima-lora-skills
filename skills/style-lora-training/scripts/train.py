"""Unified cross-platform Style LoRA trainer for Anima and SDXL / Illustrious.

Defaults to prepare-only (prints plan, writes run_meta.json, launches nothing).
Pass --execute only after verifying the plan and confirming GPU availability.
"""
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

from config import SKILL_ROOT, get_path, load_config, resolve_model


# SDXL style-focused block LR weights (9 down, 3 mid, 9 up)
SDXL_STYLE_DOWN = "0.2,0.2,0.2,0.2,0.3,0.3,0.5,0.6,0.7"
SDXL_STYLE_MID = "0.5,0.5,0.5"
SDXL_STYLE_UP = "0.8,0.9,1.0,1.0,1.0,1.0,0.9,0.8,0.7"


def _fmt_lr(v: float) -> str:
    return f"{v:.6g}"


def _build_anima_args(args, cfg: dict, run_dir: Path, weights_dir: Path, logs_dir: Path) -> tuple[list[str], dict]:
    sd_scripts = get_path(cfg, "sd_scripts_dir", required=True)
    extra_site = get_path(cfg, "extra_site_dir", required=False)
    models_dir = get_path(cfg, "models_dir", required=True)
    py = str(get_path(cfg, "python_anima", required=True))

    dit = resolve_model(models_dir, "diffusion_models", cfg["anima_unet"])
    qwen3 = resolve_model(models_dir, "text_encoders", cfg["anima_clip"])
    vae = resolve_model(models_dir, "vae", cfg["anima_vae"])
    entry = Path(__file__).resolve().with_name("anima_entry.py")

    dit_only = args.mode == "dit_only"
    # Read dataset_meta / dataset.toml to scale default epochs & prevent TE-cache/shuffle conflicts
    eff_imgs = 200
    dmeta = run_dir / "dataset_meta.json"
    if dmeta.is_file():
        eff_imgs = int(json.loads(dmeta.read_text(encoding="utf-8")).get("effective_images_per_epoch", eff_imgs))
    toml_raw = (run_dir / "dataset.toml").read_text(encoding="utf-8-sig")
    if dit_only and not args.live_te_shuffle and re.search(r"shuffle_caption\s*=\s*true", toml_raw, re.I):
        raise ValueError(
            "dataset.toml has shuffle_caption = true, which kohya rejects when caching Text Encoder outputs. "
            "Either re-run freeze_dataset.py with --no-shuffle, or pass --live-te-shuffle / --mode style_dit_te."
        )

    # Corpus-size heuristic. Evaluate saved epochs on held-out examples.
    if args.epochs > 0:
        epochs = args.epochs
    elif eff_imgs <= 180:
        epochs = 12
    elif eff_imgs <= 320:
        epochs = 10
    else:
        epochs = 8
    dim = args.dim if args.dim > 0 else 64
    alpha = args.alpha if args.alpha > 0 else dim
    grad_accum = args.grad_accum if args.grad_accum > 0 else 2
    unet_lr = args.unet_lr if args.unet_lr > 0 else (1.0 if args.optimizer == "prodigy" else 1.5e-4)
    te_lr = args.te_lr if args.te_lr > 0 else (1.0 if args.optimizer == "prodigy" else 5e-6)
    noise_offset = args.noise_offset if args.noise_offset >= 0 else 0.07
    blocks_swap = args.blocks_to_swap if args.blocks_to_swap >= 0 else (16 if (dit_only and not args.live_te_shuffle) else 20)

    total_steps = max(1, (eff_imgs * epochs) // max(1, args.batch_size * grad_accum))
    warmup_steps = 0 if args.optimizer == "prodigy" else max(10, int(round(total_steps * 0.05)))

    cmd = [
        py, "-B", "-u",
        str(entry),
        "--pretrained_model_name_or_path", str(dit),
        "--qwen3", str(qwen3),
        "--vae", str(vae),
        "--dataset_config", str(run_dir / "dataset.toml"),
        "--output_dir", str(weights_dir),
        "--output_name", args.name,
        "--save_model_as", "safetensors",
        "--network_module", "networks.lora_anima",
        "--network_dim", str(dim),
        "--network_alpha", str(alpha),
        "--learning_rate", _fmt_lr(unet_lr),
        "--max_train_epochs", str(epochs),
        "--train_batch_size", str(args.batch_size),
        "--gradient_accumulation_steps", str(grad_accum),
        "--save_every_n_epochs", str(args.save_every),
        "--save_state",
        "--save_last_n_epochs_state", "2",
        "--mixed_precision", "bf16",
        "--save_precision", "bf16",
        "--gradient_checkpointing",
        "--blocks_to_swap", str(blocks_swap),
        "--cache_latents",
        "--cache_latents_to_disk",
        "--vae_chunk_size", "64",
        "--vae_disable_cache",
        "--qwen_image_vae_2d",
        "--timestep_sampling", args.timestep_sampling,
        "--sigmoid_scale", str(args.sigmoid_scale),
        "--discrete_flow_shift", str(args.flow_shift),
        "--noise_offset", str(noise_offset),
        "--max_grad_norm", "1.0",
        "--max_data_loader_n_workers", "0",
        "--seed", str(args.seed),
        "--sdpa",
    ]
    if args.multires_noise_iterations > 0:
        cmd += [
            "--multires_noise_iterations", str(args.multires_noise_iterations),
            "--multires_noise_discount", str(args.multires_noise_discount),
        ]

    if args.optimizer == "prodigy":
        cmd += [
            "--optimizer_type", "Prodigy",
            "--optimizer_args", "decouple=True", "weight_decay=0.01", "d_coef=2.0",
            "use_bias_correction=True", "safeguard_warmup=True", "betas=0.9,0.99",
            "--lr_scheduler", "cosine",
        ]
    else:
        cmd += [
            "--optimizer_type", "AdamW8bit",
            "--lr_scheduler", "cosine",
            "--lr_warmup_steps", str(warmup_steps),
        ]

    net_args: list[str] = [f"train_llm_adapter={'true' if args.train_llm_adapter else 'false'}"]
    if args.style_focus and args.optimizer != "prodigy":
        # Regexes use fullmatch against original_name and must NOT contain commas (split delimiter)
        early_lr = _fmt_lr(unet_lr * args.early_lr_ratio)
        mid_sa_lr = _fmt_lr(unet_lr * args.mid_sa_lr_ratio)
        reg_parts = [
            f"blocks\\.[0-8]\\..*={early_lr}",
            f"blocks\\.(9|1[0-5])\\.self_attn\\..*={mid_sa_lr}",
        ]
        if args.train_llm_adapter and args.llm_adapter_lr_ratio > 0 and args.llm_adapter_lr_ratio != 1.0:
            adp_lr = _fmt_lr(unet_lr * args.llm_adapter_lr_ratio)
            reg_parts.append(f"llm_adapter\\..*={adp_lr}")
        net_args.append(f"network_reg_lrs={','.join(reg_parts)}")
    cmd += ["--network_args", *net_args]

    if dit_only:
        cmd += ["--network_train_unet_only"]
        if not args.live_te_shuffle:
            cmd += [
                "--cache_text_encoder_outputs",
                "--cache_text_encoder_outputs_to_disk",
            ]
    else:
        cmd += ["--text_encoder_lr", _fmt_lr(te_lr)]

    if args.resume:
        cmd += ["--resume", str(Path(args.resume).resolve())]
    if args.initial_epoch > 0:
        cmd += ["--initial_epoch", str(args.initial_epoch)]

    py_paths = [str(p) for p in (extra_site, sd_scripts) if p]
    env = {
        "STYLE_LORA_SD_SCRIPTS_DIR": str(sd_scripts),
        "STYLE_LORA_EXTRA_SITE_DIR": str(extra_site) if extra_site else "",
        "PYTHONPATH": os.pathsep.join(py_paths),
        "OMP_NUM_THREADS": "1",
        "ACCELERATE_MIXED_PRECISION": "bf16",
        "HF_HUB_OFFLINE": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    return cmd, env


def _build_sdxl_args(args, cfg: dict, run_dir: Path, weights_dir: Path, logs_dir: Path) -> tuple[list[str], dict]:
    sd_scripts = get_path(cfg, "sd_scripts_dir", required=True)
    models_dir = get_path(cfg, "models_dir", required=True)
    py = str(get_path(cfg, "python_sdxl", required=True))
    ckpt = resolve_model(models_dir, "checkpoints", args.base_model or cfg["sdxl_checkpoint"])
    trainer = sd_scripts / "sdxl_train_network.py"

    unet_only = args.mode == "unet_only"
    epochs = args.epochs if args.epochs > 0 else 8
    dim = args.dim if args.dim > 0 else 32
    alpha = args.alpha if args.alpha > 0 else 16
    grad_accum = args.grad_accum if args.grad_accum > 0 else 4
    unet_lr = args.unet_lr if args.unet_lr > 0 else 1e-4
    te_lr = args.te_lr if args.te_lr > 0 else 2e-5
    noise_offset = args.noise_offset if args.noise_offset >= 0 else 0.03

    eff_imgs = 200
    dmeta = run_dir / "dataset_meta.json"
    if dmeta.is_file():
        eff_imgs = int(json.loads(dmeta.read_text(encoding="utf-8")).get("effective_images_per_epoch", eff_imgs))
    total_steps = max(1, (eff_imgs * epochs) // max(1, args.batch_size * grad_accum))
    warmup_steps = max(10, int(round(total_steps * 0.05)))

    cmd = [
        py, str(trainer),
        "--pretrained_model_name_or_path", str(ckpt),
        "--dataset_config", str(run_dir / "dataset.toml"),
        "--output_dir", str(weights_dir),
        "--output_name", args.name,
        "--save_model_as", "safetensors",
        "--network_module", "networks.lora",
        "--network_dim", str(dim),
        "--network_alpha", str(alpha),
        "--optimizer_type", "AdamW8bit",
        "--learning_rate", _fmt_lr(unet_lr),
        "--unet_lr", _fmt_lr(unet_lr),
        "--lr_scheduler", "cosine",
        "--lr_warmup_steps", str(warmup_steps),
        "--max_train_epochs", str(epochs),
        "--train_batch_size", str(args.batch_size),
        "--gradient_accumulation_steps", str(grad_accum),
        "--save_every_n_epochs", str(args.save_every),
        "--save_state",
        "--save_last_n_epochs_state", "2",
        "--mixed_precision", "bf16",
        "--save_precision", "bf16",
        "--gradient_checkpointing",
        "--cache_latents",
        "--cache_latents_to_disk",
        "--min_snr_gamma", "5",
        "--noise_offset", str(noise_offset),
        "--max_grad_norm", "1.0",
        "--max_token_length", "225",
        "--seed", str(args.seed),
        "--sdpa",
    ]

    if args.style_focus:
        cmd += [
            "--network_args",
            f"down_lr_weight={SDXL_STYLE_DOWN}",
            f"mid_lr_weight={SDXL_STYLE_MID}",
            f"up_lr_weight={SDXL_STYLE_UP}",
        ]

    if unet_only:
        cmd += ["--network_train_unet_only", "--cache_text_encoder_outputs"]
    else:
        cmd += ["--text_encoder_lr", _fmt_lr(te_lr)]

    if args.resume:
        cmd += ["--resume", str(Path(args.resume).resolve())]
    if args.initial_epoch > 0:
        cmd += ["--initial_epoch", str(args.initial_epoch)]

    env = {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    return cmd, env


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare or run a style LoRA training job (Anima or SDXL/Illustrious).")
    ap.add_argument("run", type=Path, help="Run directory containing dataset.toml (from freeze_dataset.py)")
    ap.add_argument("--arch", choices=("anima", "sdxl"), required=True)
    ap.add_argument("--name", required=True, help="Output LoRA name (ASCII letters, digits, '_', '-')")
    ap.add_argument("--mode", choices=("dit_only", "style_dit_te", "unet_te", "unet_only"), default="",
                    help="Default: dit_only (anima, Pure DiT) or unet_te (sdxl)")
    ap.add_argument("--live-te-shuffle", action="store_true",
                    help="Anima dit_only: keep Qwen3 frozen without caching TE outputs so shuffle_caption=true works")
    ap.add_argument("--optimizer", choices=("adamw8bit", "prodigy"), default="adamw8bit")
    ap.add_argument("--epochs", type=int, default=0, help="0 = arch default (auto-scaled 8-12 anima, 8 sdxl)")
    ap.add_argument("--dim", type=int, default=0, help="0 = arch default (64 anima, 32 sdxl)")
    ap.add_argument("--alpha", type=int, default=0, help="0 = arch default (dim=64 for anima, 16 for sdxl)")
    ap.add_argument("--unet-lr", type=float, default=0.0, help="0 = arch default (1.5e-4 anima, 1e-4 sdxl)")
    ap.add_argument("--te-lr", type=float, default=0.0, help="0 = arch default (5e-6 anima optional TE, 2e-5 sdxl)")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=0, help="0 = arch default (2 anima, 4 sdxl)")
    ap.add_argument("--save-every", type=int, default=2)
    ap.add_argument("--noise-offset", type=float, default=-1.0, help="<0 = arch default (0.07 anima via anima_entry hook, 0.03 sdxl)")
    ap.add_argument("--multires-noise-iterations", type=int, default=0,
                    help="Multi-resolution noise iterations (0 = off; active on both SDXL and Anima via anima_entry hook)")
    ap.add_argument("--multires-noise-discount", type=float, default=0.3,
                    help="Multi-resolution noise discount (default 0.3)")
    ap.add_argument("--timestep-sampling", default="shift", help="Anima timestep sampling (default: shift)")
    ap.add_argument("--sigmoid-scale", type=float, default=1.3, help="Anima sigmoid_scale for shift/sigmoid sampling (default: 1.3)")
    ap.add_argument("--flow-shift", type=float, default=2.5, help="Anima discrete_flow_shift (2.5 aligns with inference shift=3.0 global lighting)")
    ap.add_argument("--blocks-to-swap", type=int, default=-1, help="Anima blocks_to_swap (-1 = auto)")
    ap.add_argument("--no-style-focus", dest="style_focus", action="store_false",
                    help="Disable style-targeted block LR weighting (not recommended)")
    ap.set_defaults(style_focus=True)
    ap.add_argument("--early-lr-ratio", type=float, default=0.72, help="Anima blocks 0-8 LR ratio when --style-focus is on")
    ap.add_argument("--mid-sa-lr-ratio", type=float, default=0.85, help="Anima blocks 9-15 self_attn LR ratio when --style-focus is on")
    ap.add_argument("--train-llm-adapter", dest="train_llm_adapter", action="store_true",
                    help="Anima: train in-DiT 6-layer llm_adapter (default ON; ComfyUI-native, keeps Qwen3 frozen)")
    ap.add_argument("--no-train-llm-adapter", dest="train_llm_adapter", action="store_false",
                    help="Anima: disable in-DiT llm_adapter LoRA (strictly DiT blocks only)")
    ap.set_defaults(train_llm_adapter=True)
    ap.add_argument("--llm-adapter-lr-ratio", type=float, default=0.60, help="Anima llm_adapter LR ratio when --train-llm-adapter and --style-focus are on")
    ap.add_argument("--base-model", default="", help="Optional SDXL checkpoint override")
    ap.add_argument("--resume", default="", help="Optional state directory to resume from")
    ap.add_argument("--initial-epoch", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--execute", action="store_true", help="Actually launch training (default is prepare-only)")
    args = ap.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        raise ValueError(f"Invalid --name {args.name!r}: use only ASCII letters, digits, '_' and '-'.")

    modes = {"anima": ("dit_only", "style_dit_te"), "sdxl": ("unet_te", "unet_only")}
    if not args.mode:
        args.mode = modes[args.arch][0]
    if args.mode not in modes[args.arch]:
        ap.error(f"--mode for {args.arch} must be one of {modes[args.arch]}")
    if args.arch == "sdxl" and args.optimizer != "adamw8bit":
        ap.error("SDXL supports only --optimizer adamw8bit in this launcher")

    run_dir = args.run.resolve()
    if not (run_dir / "dataset.toml").is_file():
        raise FileNotFoundError(f"Missing dataset.toml in {run_dir}. Run freeze_dataset.py first.")

    if args.execute:
        from selection import verify
        verify(run_dir,args.arch)
    cfg = load_config(args.config)
    weights_dir = run_dir / "weights"
    logs_dir = run_dir / "logs"
    weights_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if args.arch == "anima":
        cmd, extra_env = _build_anima_args(args, cfg, run_dir, weights_dir, logs_dir)
    else:
        cmd, extra_env = _build_sdxl_args(args, cfg, run_dir, weights_dir, logs_dir)

    meta = {
        "arch": args.arch,
        "name": args.name,
        "mode": args.mode,
        "optimizer": args.optimizer,
        "style_focus": args.style_focus,
        "command": cmd,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Style LoRA Plan ({args.arch} / {args.mode})")
    print(f"  run_dir     : {run_dir}")
    print(f"  output      : {weights_dir / (args.name + '.safetensors')}")
    print(f"  style_focus : {args.style_focus}")
    print(f"  command     : {' '.join(cmd)}")

    if not args.execute:
        print("\nprepare-only: training not started (pass --execute after approval).")
        return 0

    sd_scripts = get_path(cfg, "sd_scripts_dir", required=True)
    env = dict(os.environ)
    env.update(extra_env)
    log_path = logs_dir / f"{args.name}.out.log"
    print(f"\nLaunching training -> {log_path}")
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(sd_scripts),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            lf.write(line)
        return proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())
