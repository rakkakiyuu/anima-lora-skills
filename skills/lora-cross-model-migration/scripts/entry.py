"""Training entry wrapper that aligns Qwen3/T5 tokenizers with local ComfyUI and installs optional prompt conditioning."""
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

cfg = load_config()
repo = get_path(cfg, "sd_scripts_dir", required=True)
extra_site = get_path(cfg, "extra_site_dir", required=False)
comfy_dir = get_path(cfg, "comfyui_dir", required=False)

for p in (extra_site, repo):
    if p and str(p) not in sys.path:
        sys.path.insert(0, str(p))

# Compatibility shim for transformers >= 5.x with older diffusers/sd-scripts builds
import transformers.utils as _tf_utils

for _attr, _val in (
    ("FLAX_WEIGHTS_NAME", "flax_model.msgpack"),
    ("FLAX_WEIGHTS_INDEX_NAME", "flax_model.msgpack.index.json"),
):
    if not hasattr(_tf_utils, _attr):
        setattr(_tf_utils, _attr, _val)

SKIP_TOK_CHECK = os.environ.get("MIGRATION_SKIP_TOKENIZER_CHECK", "").strip() in ("1", "true", "yes")


def _dataset_dir() -> Path:
    raw = os.environ.get("MIGRATION_DATASET", "").strip()
    if not raw:
        raise RuntimeError("MIGRATION_DATASET environment variable is required when running entry.py.")
    return Path(raw)


if "--help" not in sys.argv and comfy_dir is not None:
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer, Qwen2Tokenizer, T5TokenizerFast

    _orig_auto = AutoTokenizer.from_pretrained

    def _load_qwen(path, *args, **kw):
        if Path(path).name != "qwen3_06b":
            return _orig_auto(path, *args, **kw)
        folder = comfy_dir / "comfy" / "text_encoders" / "qwen25_tokenizer"
        if not folder.exists():
            return _orig_auto(path, *args, **kw)
        tok = Qwen2Tokenizer.from_pretrained(str(folder), local_files_only=True)
        if not SKIP_TOK_CHECK:
            vocab = json.loads((folder / "vocab.json").read_bytes())
            raw = json.loads((Path(path) / "tokenizer.json").read_bytes())
            old = raw["model"]["vocab"]
            diff = vocab.items() - old.items()
            if len(old) != len(vocab) or not (diff <= {("AAAAAAAA", 57905)}):
                raise RuntimeError(
                    f"Unexpected Qwen3/ComfyUI tokenizer vocab diff (len {len(old)} vs {len(vocab)}, "
                    f"extra={len(diff)}). Inspect tokenizer compatibility or set MIGRATION_SKIP_TOKENIZER_CHECK=1."
                )
            raw["model"]["vocab"] = vocab
            check = Tokenizer.from_str(json.dumps(raw, ensure_ascii=False))
            if tok.pad_token_id != 151643:
                raise RuntimeError(f"Unexpected Qwen3 pad_token_id={tok.pad_token_id} (expected 151643)")
            caps = list(_dataset_dir().glob("*.txt"))
            for f in caps:
                s = f.read_text(encoding="utf-8-sig")
                if tok(s)["input_ids"] != check.encode(s).ids:
                    raise RuntimeError(f"Qwen3 tokenizer mismatch against ComfyUI on {f.name}")
            print("verified Qwen3 tokenizer against ComfyUI tokenizer", len(caps))
        return tok

    AutoTokenizer.from_pretrained = staticmethod(_load_qwen)

    from library import anima_utils

    def _load_t5(path=None):
        folder = comfy_dir / "comfy" / "text_encoders" / "t5_tokenizer"
        tok = T5TokenizerFast.from_pretrained(str(folder), local_files_only=True)
        if not SKIP_TOK_CHECK:
            check = Tokenizer.from_file(str(folder / "tokenizer.json"))
            caps = list(_dataset_dir().glob("*.txt"))
            for f in caps:
                s = f.read_text(encoding="utf-8-sig")
                if tok(s)["input_ids"] != check.encode(s).ids:
                    raise RuntimeError(f"T5 tokenizer mismatch against ComfyUI on {f.name}")
            print("verified T5 tokenizer against ComfyUI tokenizer", len(caps))
        return tok

    if (comfy_dir / "comfy" / "text_encoders" / "t5_tokenizer").exists():
        anima_utils.load_t5_tokenizer = _load_t5

if "--help" not in sys.argv:
    from library.strategy_anima import AnimaTokenizeStrategy

    conditioning = runpy.run_path(str(Path(__file__).with_name("conditioning.py")))
    conditioning["install"](AnimaTokenizeStrategy, _dataset_dir())

if os.environ.get("MIGRATION_REVIEW_PAUSE") == "1":
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Review pause requires single-process training")
    import train_network
    from review_pause import install
    install(train_network.NetworkTrainer)

target = repo / "anima_train_network.py"
sys.argv[0] = str(target)
runpy.run_path(str(target), run_name="__main__")
