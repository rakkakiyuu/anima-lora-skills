"""Offline source LoRA header & metadata inspector plus shared JSON/file utilities.

Stdlib-only so trigger/tag inspection works with zero external dependencies or config.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import struct
import uuid
from pathlib import Path


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def put(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.part")
    tmp.write_bytes(raw)
    os.replace(tmp, path)


def read(path: Path):
    return json.loads(Path(path).read_bytes())


def local_name(name: str) -> str:
    if not name or Path(name).name != name or ":" in name or name in (".", ".."):
        raise ValueError(f"Invalid local name: {name!r}")
    return name


def description_blocks(info: dict) -> list[str]:
    text = (info.get("description") or "") + " " + (info.get("modelDescription") or "")
    blocks: list[str] = []
    for match in re.finditer(r"<code\b[^>]*>(.*?)</code>", text, re.I | re.S):
        phrase = " ".join(html.unescape(re.sub(r"<[^>]*>", " ", match[1])).split())
        if phrase.count(",") >= 2 and phrase not in blocks:
            blocks.append(phrase)
    return blocks


def annotation_evidence(info: dict) -> dict:
    """Source caption frequencies, never assertions about visible pixels."""
    data = info.get("ss_datasets") or []
    if isinstance(data, dict):
        data = [data]
    freq = info.get("ss_tag_frequency") or {}
    if not freq and len(data) == 1 and isinstance(data[0], dict):
        freq = data[0].get("tag_frequency") or {}
    dirs = info.get("ss_dataset_dirs") or {}
    if not isinstance(dirs, dict):
        return {}
    result = {}
    for key, item in dirs.items():
        if not isinstance(item, dict):
            continue
        n = item.get("img_count")
        repeats = item.get("n_repeats", item.get("num_repeats"))
        counts = freq.get(key) if isinstance(freq, dict) else None
        if type(n) is not int or n <= 0:
            continue
        result[key] = {
            "images": n,
            "repeated": n * repeats if type(repeats) is int and repeats > 0 else None,
            "all_image_tags": sorted(t for t, count in counts.items() if count == n)
                              if isinstance(counts, dict) else None,
        }
    return result


def inspect(file: Path) -> dict:
    file = Path(file)
    with file.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if not 0 < header_len <= 100_000_000:
            raise ValueError("invalid safetensors header size")
        meta = json.loads(f.read(header_len)).get("__metadata__", {})

    side = Path(str(file) + ".civitai.info")
    info = json.loads(side.read_text(encoding="utf-8-sig")) if side.exists() else {}
    result = {
        "source": str(file.resolve()),
        "sha256": sha(file.read_bytes()),
        "base": info.get("baseModel", meta.get("ss_base_model_version")),
        "version": info.get("versionId"),
        "has_civitai_info": side.exists(),
        "published": info.get("trainedWords", []),
    }
    result["description_candidates"] = [b for b in description_blocks(info) if b not in result["published"]]
    for field in ("ss_dataset_dirs", "ss_tag_frequency", "ss_datasets"):
        raw = meta.get(field)
        try:
            result[field] = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            result[field] = None
            result.setdefault("unreadable_fields", []).append(field)
    result["annotation_evidence"] = annotation_evidence(result)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect a source LoRA safetensors header and optional .civitai.info.")
    p.add_argument("operation", choices=["inspect"])
    p.add_argument("input", type=Path, help="Path to source .safetensors LoRA")
    p.add_argument("output", type=Path, help="Output JSON path (e.g. source_inspect.json)")
    a = p.parse_args()
    put(a.output, inspect(a.input))
    print(f"Inspected {a.input} -> {a.output}")


if __name__ == "__main__":
    main()
