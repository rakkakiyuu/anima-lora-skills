"""Optional Anima prompt-prefix wrapper applied at tokenization, before disk caching."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from config import load_config

PREFIX = str(load_config().get("anima_prompt_prefix", "") or "")


def wrap(s):
    if isinstance(s, (list, tuple)):
        return [wrap(x) for x in s]
    if not PREFIX:
        return s
    if "<Prompt Start>" in s and not s.startswith(PREFIX):
        raise ValueError("foreign or misplaced prompt prefix")
    if s.startswith(PREFIX) and "<Prompt Start>" in s[len(PREFIX):]:
        raise ValueError("duplicate prompt prefix")
    return s if s.startswith(PREFIX) else PREFIX + s


def install(cls, dataset: Path) -> None:
    if getattr(cls, "_migration_conditioning", False):
        return
    original = cls.tokenize
    data = {p.name: wrap(p.read_text(encoding="utf-8-sig").strip()) for p in dataset.glob("*.txt")}
    if not data:
        raise ValueError("empty training dataset")
    out = dataset.parent / "effective-captions.json"
    if out.exists() and json.loads(out.read_bytes()) != data:
        raise ValueError("stale captions; use fresh run")
    if not out.exists():
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def tokenize(self, text):
        return original(self, wrap(text))

    cls.tokenize = tokenize
    cls._migration_conditioning = True
    print("effective prompts", len(data), "prefix=", repr(PREFIX))
