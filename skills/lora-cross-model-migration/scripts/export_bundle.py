"""Export a verified Anima LoRA bundle (weight + preview PNG + triggers JSON) to any target folder."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import uuid
from pathlib import Path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write(target: Path, data: bytes) -> None:
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.part")
    tmp.write_bytes(data)
    os.replace(tmp, target)


def export_bundle(weight: Path, run_dir: Path, out_dir: Path, name: str, cover: Path | None, dry_run: bool, strength: float = 0.8) -> None:
    if not 0 < strength < float("inf"):
        raise ValueError("Strength must be positive and finite")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.safetensors", name) or ".." in name:
        raise ValueError(f"Unsafe filename: {name!r} (use ASCII letters, digits, '.', '_', '-' ending in .safetensors)")

    groups_path = run_dir / "groups.json"
    if not groups_path.is_file():
        raise FileNotFoundError(f"Missing {groups_path}; pass --run <run_dir> if the weight was moved.")

    cover_bytes: bytes | None = None
    if cover is not None:
        cover_resolved = cover.resolve(strict=True)
        cover_bytes = cover_resolved.read_bytes()
        if not cover_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Cover image must be a PNG: {cover_resolved}")

    data = weight.read_bytes()
    header_len = int.from_bytes(data[:8], "little")
    header = json.loads(data[8 : 8 + header_len])
    if header.get("__metadata__", {}).get("ss_base_model_version") != "anima":
        raise ValueError("Weight is not an Anima LoRA (ss_base_model_version != 'anima')")

    groups_doc = json.loads(groups_path.read_bytes())
    digest = sha256_bytes(data)

    triggers = {
        "file": name,
        "base_model": "Anima",
        "recommended_weight": strength,
        "sha256": digest,
        "groups": [
            {
                "group": g.get("group", i + 1),
                "prompt": g["prompt"],
                "tags": g["tags"],
            }
            for i, g in enumerate(groups_doc["groups"])
        ],
    }

    dest_weight = out_dir / name
    dest_json = out_dir / f"{dest_weight.stem}.triggers.json"
    dest_cover = out_dir / f"{dest_weight.stem}.preview.png"

    print("target weight:", dest_weight)
    print("target triggers:", dest_json)
    if cover is not None:
        print("target cover:", dest_cover)
    print("sha256:", digest)

    if dry_run:
        print("DRY RUN OK (pass --write to export)")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write(dest_weight, data)
    atomic_write(dest_json, json.dumps(triggers, ensure_ascii=False, indent=2).encode("utf-8"))
    if cover_bytes is not None:
        atomic_write(dest_cover, cover_bytes)

    assert sha256_bytes(dest_weight.read_bytes()) == digest, "Readback SHA-256 mismatch"
    print("EXPORTED & VERIFIED:", dest_weight)


def main() -> None:
    p = argparse.ArgumentParser(description="Export a verified Anima LoRA bundle.")
    p.add_argument("weight", type=Path, help="Path to trained .safetensors file")
    p.add_argument("out_dir", type=Path, help="Destination directory (e.g. ComfyUI/models/loras)")
    p.add_argument("--name", required=True, help="Output filename, e.g. Character_Anima.safetensors")
    p.add_argument("--run", type=Path, default=None, help="Run directory containing groups.json (defaults to weight's grandparent)")
    p.add_argument("--cover", type=Path, default=None, help="Optional PNG cover preview")
    p.add_argument("--strength", type=float, default=0.8)
    p.add_argument("--write", action="store_true", help="Write files (default is dry-run)")
    a = p.parse_args()
    weight = a.weight.resolve(strict=True)
    run_dir = a.run.resolve(strict=True) if a.run else weight.parent.parent
    export_bundle(weight, run_dir, a.out_dir.resolve(), a.name, a.cover, not a.write, a.strength)


if __name__ == "__main__":
    main()
