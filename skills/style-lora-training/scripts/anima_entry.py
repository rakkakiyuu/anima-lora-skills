"""Portable launcher wrapper for sd-scripts Anima training.

Handles:
  1. Injecting optional extra_site_dir and sd_scripts_dir into sys.path (needed for
     Windows embedded Python where ._pth ignores PYTHONPATH).
  2. Compatibility shim for transformers >= 5.x (FLAX_WEIGHTS_NAME + Qwen3 BPE
     tokenizer alignment with local ComfyUI qwen25_tokenizer / t5_tokenizer).
"""
from __future__ import annotations

import json
import os
import runpy
import sys
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from config import get_path, load_config


def main() -> None:
    cfg = load_config()
    sd_scripts_env = os.environ.get("STYLE_LORA_SD_SCRIPTS_DIR", "").strip()
    extra_site_env = os.environ.get("STYLE_LORA_EXTRA_SITE_DIR", "").strip()

    repo = Path(sd_scripts_env).resolve() if sd_scripts_env else get_path(cfg, "sd_scripts_dir", required=True)
    extra_site = Path(extra_site_env).resolve() if extra_site_env else get_path(cfg, "extra_site_dir", required=False)
    comfy_dir = get_path(cfg, "comfyui_dir", required=False)

    assert repo is not None
    trainer = repo / "anima_train_network.py"
    if not trainer.is_file():
        raise FileNotFoundError(f"anima_train_network.py not found under {repo}")

    for entry in (extra_site, repo):
        if entry and str(entry) not in sys.path:
            sys.path.insert(0, str(entry))

    # Compatibility shim for transformers >= 5.x with older diffusers/sd-scripts
    import transformers.utils as _tf_utils

    for _attr, _val in (
        ("FLAX_WEIGHTS_NAME", "flax_model.msgpack"),
        ("FLAX_WEIGHTS_INDEX_NAME", "flax_model.msgpack.index.json"),
    ):
        if not hasattr(_tf_utils, _attr):
            setattr(_tf_utils, _attr, _val)

    # Align Qwen3 / T5 tokenizers with ComfyUI when transformers >= 5.x rejects sd-scripts' bundled qwen3_06b BPE
    if "--help" not in sys.argv and comfy_dir is not None:
        from transformers import AutoTokenizer, Qwen2Tokenizer, T5TokenizerFast

        _orig_auto = AutoTokenizer.from_pretrained

        def _load_qwen(path, *args, **kw):
            if Path(path).name != "qwen3_06b":
                return _orig_auto(path, *args, **kw)
            folder = comfy_dir / "comfy" / "text_encoders" / "qwen25_tokenizer"
            if not folder.exists():
                return _orig_auto(path, *args, **kw)
            tok = Qwen2Tokenizer.from_pretrained(str(folder), local_files_only=True)
            vocab = json.loads((folder / "vocab.json").read_bytes())
            raw = json.loads((Path(path) / "tokenizer.json").read_bytes())
            old = raw["model"]["vocab"]
            diff = vocab.items() - old.items()
            if len(old) != len(vocab) or not (diff <= {("AAAAAAAA", 57905)}):
                raise RuntimeError(
                    f"Unexpected Qwen3/ComfyUI tokenizer vocab diff (len {len(old)} vs {len(vocab)}, extra={len(diff)})."
                )
            if tok.pad_token_id != 151643:
                raise RuntimeError(f"Unexpected Qwen3 pad_token_id={tok.pad_token_id} (expected 151643)")
            print("Aligned Qwen3 tokenizer with local ComfyUI qwen25_tokenizer", flush=True)
            return tok

        AutoTokenizer.from_pretrained = staticmethod(_load_qwen)

        t5_folder = comfy_dir / "comfy" / "text_encoders" / "t5_tokenizer"
        if t5_folder.exists():
            from library import anima_utils

            def _load_t5(path=None):
                return T5TokenizerFast.from_pretrained(str(t5_folder), local_files_only=True)

            anima_utils.load_t5_tokenizer = _load_t5

    # Enable real --noise_offset and --multires_noise_iterations in Anima Rectified Flow.
    # Upstream sd-scripts/anima_train_network.py samples raw torch.randn_like(latents) and
    # never applies these flags; mutating `noise` in-place here keeps BOTH
    # noisy_model_input = (1 - sigma) * latents + sigma * noise AND target = noise - latents consistent.
    if "--help" not in sys.argv:
        from library import custom_train_functions, flux_train_utils

        _orig_get_noisy = flux_train_utils.get_noisy_model_input_and_timesteps
        _logged_noise_hook = False

        def _patched_get_noisy(args, noise_scheduler, latents, noise, device, dtype, *extra, **kw):
            nonlocal _logged_noise_hook
            mr_iters = getattr(args, "multires_noise_iterations", None) or 0
            n_off = getattr(args, "noise_offset", None) or 0.0
            if mr_iters > 0 or n_off > 0.0:
                if not _logged_noise_hook:
                    print(
                        f"Active Anima Rectified-Flow noise hook: noise_offset={n_off}, "
                        f"multires_noise_iterations={mr_iters}, discount={getattr(args, 'multires_noise_discount', 0.3)}",
                        flush=True,
                    )
                    _logged_noise_hook = True
                mod = noise
                if mr_iters > 0:
                    mod = custom_train_functions.pyramid_noise_like(
                        mod.clone(),
                        mod.device,
                        iterations=int(mr_iters),
                        discount=float(getattr(args, "multires_noise_discount", 0.3)),
                    )
                if n_off > 0.0:
                    mod = custom_train_functions.apply_noise_offset(
                        latents, mod, float(n_off), getattr(args, "adaptive_noise_scale", None)
                    )
                noise.copy_(mod)
            return _orig_get_noisy(args, noise_scheduler, latents, noise, device, dtype, *extra, **kw)

        flux_train_utils.get_noisy_model_input_and_timesteps = _patched_get_noisy

    sys.argv = [str(trainer), *sys.argv[1:]]
    runpy.run_path(str(trainer), run_name="__main__")


if __name__ == "__main__":
    main()
