"""Install a verified Anima LoRA into local SD Studio. Dry run by default."""
import argparse
import hashlib
import json
import os
import re
import sys
import uuid
from pathlib import Path

CLIENT_RAW = os.environ.get("SD_STUDIO_CLIENT_DIR", "").strip()
if not CLIENT_RAW:
    raise RuntimeError("Set SD_STUDIO_CLIENT_DIR to your local SD Studio client directory before running this optional integration.")
CLIENT = Path(CLIENT_RAW)
sys.path.insert(0, str(CLIENT))
import resources as R


def dump(x) -> bytes:
    return json.dumps(x, ensure_ascii=False, indent=1).encode("utf-8")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def clean(tags: list[str]) -> list[str]:
    check(isinstance(tags, list) and tags, "require nonempty tags")
    for tag in tags:
        check(isinstance(tag, str) and tag.strip() == tag and tag and not re.search(r"[,<>\r\n]", tag), f"invalid tag: {tag!r}")
    check(len({t.lower() for t in tags}) == len(tags), "duplicate tags")
    return tags


def run(weight: Path, spec: Path, evidence: Path, install: bool, replace: bool):
    cfg = json.loads(spec.read_bytes())
    data = weight.read_bytes()
    check(digest(data) == cfg["sha256"], "weight sha256 mismatch")
    header = json.loads(data[8:8 + int.from_bytes(data[:8], "little")])
    check(header["__metadata__"]["ss_base_model_version"] == "anima", "not an Anima LoRA")

    name = cfg["file"]
    check(re.fullmatch(r"[\w-]+\.safetensors", name), "safe filename required")
    dest = R.A1111_MODELS / "loras" / name
    key = dest.stem
    check(R.parse_variant(key)[0] == key and dest.parent.is_dir(), "variant/folder check failed")

    run_dir = weight.parent.parent
    manifest = json.loads((run_dir / "author-groups.json").read_bytes())
    groups_doc = json.loads((run_dir / "groups.json").read_bytes())
    ledger = json.loads((run_dir / "ledger.json").read_bytes())
    layer1 = [g["prompt"] for g in groups_doc["groups"]]

    idx = manifest["base_index"]
    base = clean(cfg["base"]) if cfg.get("base") else []
    check(bool(base) == (idx is not None), "base must match author base_index")

    ordered = list(range(len(layer1)))
    if base:
        pos = next(i for i, g in enumerate(manifest["groups"]) if g["index"] == idx and "variant" not in g)
        ordered.remove(pos)
        ordered.insert(0, pos)

    parts = ([base] if base else []) + [clean(g) for g in cfg["outfits"]]
    check([", ".join(tags) for tags in parts] == [layer1[i] for i in ordered], "package prompts must match run/groups.json Layer 1 prompts")
    for k in range(1, len(parts) + 1):
        check(any(r["group"] == k for r in ledger), f"missing training images for group {k}")

    fixed = []
    names = cfg.get("outfit_labels") or [f"衣装{i + 1}" for i in range(len(cfg["outfits"]))]
    check(len(names) == len(cfg["outfits"]) and all(isinstance(n, str) and n.strip() for n in names), "invalid outfit_labels")
    labels = (["ベース"] if base else []) + names
    check(len(set(labels)) == len(labels) and all(n.lower() not in ("base", "ベース") for n in names), "invalid or duplicate label")

    groups = [{"id": f"block-{i}", "name": labels[i], "prompt": ", ".join(tags)} for i, tags in enumerate(parts)]
    entry = R.normalize_structured_override(fixed, groups)
    blocks = [
        {"id": g["id"], "label": g["name"], "tags": g["tags"], "prompt": g["prompt"], "token": g["tags"][0], "source": "local_migration"}
        for g in entry["groups"]
    ]
    side = {
        "schema": R.GROUP_SCHEMA,
        "parser": R.GROUP_PARSER,
        "status": "manual",
        "source": "trained",
        "file": name,
        "baseModel": "Anima",
        "base_triggers": fixed,
        "groups": blocks,
        "blocks": blocks,
        "outfits": blocks[int(bool(base)):],
        "trainedWords": [g["prompt"] for g in blocks],
        "warnings": cfg.get("warnings", []),
        "sha256": cfg["sha256"],
    }

    path = R.LORA_TRIGGERS_PATH
    check(path.parent.resolve() == (CLIENT / "data").resolve(), "unexpected override path")
    before = path.read_bytes() if path.exists() else None
    raw = json.loads(before) if before is not None else {}
    check(isinstance(raw, dict), "invalid lora_triggers.json")
    if not replace:
        check(all(k.casefold() != key.casefold() or (k == key and raw[k] == entry) for k in raw), "existing override (pass --replace to update)")

    image = Path(cfg["cover"])
    if not image.is_absolute():
        image = spec.resolve().parent / image
    record = json.loads(image.with_suffix(".json").read_bytes())
    picture = image.read_bytes()
    check(image.suffix.lower() == ".png" and picture.startswith(b"\x89PNG\r\n\x1a\n"), "cover must be a PNG")
    check(record["sha256"] == digest(picture) and record["lora_sha256"] == cfg["sha256"], "cover provenance mismatch")
    loaders = [x["inputs"] for x in record["graph"].values() if "lora_name" in x["inputs"]]
    check(len(loaders) == 1 and float(loaders[0]["strength_model"]) == 0.8, "cover must use one character LoRA at 0.8")

    pair = [
        (R.group_sidecar_path(dest), dump(side)),
        (dest.with_suffix(".preview.png"), picture),
        (dest, data),
    ]
    if not replace:
        for target, body in pair:
            check(not target.exists() or target.read_bytes() == body, f"file collision: {target} (pass --replace to update)")

    print("target:", dest)
    print("labels:", labels)
    if not install:
        print("DRY RUN OK (pass --install to write)")
        return

    evidence.mkdir(parents=True, exist_ok=True)
    backup = evidence / "before.json"
    if not backup.exists():
        backup.write_bytes(dump({"key": key, "previous": raw.get(key), "prior_hash": digest(before or b"")}))

    for target, body in pair:
        tmp = target.with_name(target.name + "." + uuid.uuid4().hex + ".part")
        tmp.write_bytes(body)
        os.replace(tmp, target)

    raw[key] = entry
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".part")
    tmp.write_bytes(dump(raw))
    check((path.read_bytes() if path.exists() else None) == before, "concurrent trigger edit detected")
    os.replace(tmp, path)

    # Full readback verification
    check(json.loads(path.read_bytes()) == raw and digest(dest.read_bytes()) == cfg["sha256"], "readback mismatch")
    item = next(x for x in R.list_loras() if x["base"] == key)
    check(Path(item["path"]).samefile(dest) and item["fixed_triggers"] == fixed, "installed path or base mismatch")
    outfits = {o["id"]: o["label"] for o in item["outfits"]}
    check([outfits[g["id"]] for g in item["blocks"]] == labels and [g["tags"] for g in item["blocks"]] == parts, "installed groups mismatch")
    check(R.lora_tags(dest, key)["base_model"] == "Anima", "installed base_model != Anima")
    cover, kind = R.cover_path(key, dest)
    check(item["cover"] and cover and cover.is_file(), "missing installed cover")
    (evidence / "library.json").write_bytes(dump(item))
    print("INSTALLED & VERIFIED:", key, cfg["sha256"], "cover:", kind, cover)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weight", type=Path)
    p.add_argument("spec", type=Path)
    p.add_argument("evidence", type=Path)
    p.add_argument("--install", action="store_true")
    p.add_argument("--replace", action="store_true")
    a = p.parse_args()
    run(a.weight, a.spec, a.evidence, a.install, a.replace)
