"""Preserve intact author prompts.

When a `.civitai.info` sidecar with `trainedWords` exists, every group and any
variant derivation is strictly verified against the verbatim author text.
When no `.civitai.info` sidecar exists, manual groups declared in `author.json`
are validated for structure, uniqueness, and base_index consistency.
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from lab import description_blocks, inspect, local_name, put, read, sha  # noqa: F401


def require(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def _expand_manual(manifest: dict) -> list[str]:
    raw_groups = manifest.get("groups") or []
    require(isinstance(raw_groups, list) and len(raw_groups) >= 1, "author.json must declare at least one group")
    groups: list[str] = []
    indices: list[int] = []
    for g in raw_groups:
        i = g.get("index")
        text = g.get("text")
        require(type(i) is int and i >= 1, f"invalid group index: {i!r}")
        require(isinstance(text, str) and text.strip() and "\n" not in text, f"invalid group text for index {i}")
        indices.append(i)
        groups.append(text.strip())
    require(indices == list(range(1, len(groups) + 1)), "manual group indices must be sequential 1..N")
    require(len(set(groups)) == len(groups), "duplicate prompts in author.json")
    require("base_index" in manifest, "declare base_index as null or group index")
    base = manifest["base_index"]
    require(
        base is None or (type(base) is int and base in indices and str(manifest.get("base_evidence", "")).strip()),
        "base_index requires a valid index and non-empty base_evidence",
    )
    print("Note: no .civitai.info published triggers found; using manual groups from author.json.")
    return groups


def apply_tag_overrides(block: str, overrides: dict[str, str]) -> str:
    if not overrides:
        return block
    norm = {k.strip().lower(): v.strip() for k, v in overrides.items() if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip()}
    if not norm:
        return block
    out: list[str] = []
    seen: set[str] = set()
    for raw in block.split(","):
        t = raw.strip()
        if not t:
            continue
        nt = norm.get(t.lower(), t)
        key = nt.lower()
        if key not in seen:
            seen.add(key)
            out.append(nt)
    return ", ".join(out)


def override_negatives(manifest: dict) -> list[str]:
    ov = manifest.get("tag_overrides") or {}
    if not isinstance(ov, dict):
        return []
    out: list[str] = []
    for k, v in ov.items():
        ks = str(k).strip()
        vs = str(v).strip()
        if ks and vs and ks.lower() != vs.lower():
            out.append(ks)
    return out


def expand(src: dict, manifest: dict) -> list[str]:
    require(src["sha256"] == manifest["sha256"], "source sha256 mismatch")

    sidecar = Path(src["source"] + ".civitai.info")
    if not sidecar.exists() or not src.get("published"):
        return _expand_manual(manifest)

    require(src["version"] == manifest.get("version"), "source version mismatch")
    overrides = manifest.get("tag_overrides") or {}
    require(
        isinstance(overrides, dict)
        and all(isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip() for k, v in overrides.items()),
        "tag_overrides must be a dict of non-empty string pairs",
    )
    info = read(sidecar)
    desc = " ".join(
        html.unescape(re.sub(r"<[^>]*>", " ", (info.get("description") or "") + " " + (info.get("modelDescription") or ""))).split()
    )

    groups: list[str] = []
    for g in manifest["groups"]:
        i = g["index"]
        require(type(i) is int and 1 <= i <= len(src["published"]), "index out of range")
        block = src["published"][i - 1]
        if "variant" in g:
            v = g["variant"]
            require(len(v["excerpt"]) >= 15 and v["excerpt"] in desc, "unverified variant source")
            if v.get("literal") is True:
                require(set(v) == {"literal", "excerpt"} and v["excerpt"] in description_blocks(info), "expected full author code block")
                require(
                    v["excerpt"].split(",")[0].strip() == block.split(",")[0].strip(),
                    "variant index must reference the published parent, not the expanded position",
                )
                block = v["excerpt"]
            tags = block.split(", ")
            for key, val in v.get("replace", {}).items():
                require(key in tags and val in v["excerpt"] and key in v["excerpt"], "replace")
                tags[tags.index(key)] = val
            for tag in v.get("remove", []):
                require(tag in v["excerpt"], "remove")
                tags.remove(tag)
            for tag in v.get("add", []):
                require(tag in v["excerpt"] and tag not in tags, "add")
                tags.append(tag)
            block = ", ".join(tags)
        expected = apply_tag_overrides(block, overrides)
        require(g["text"] == expected and expected.strip() and "\n" not in expected, f"author text mismatch for published index {i}")
        groups.append(expected)

    require(bool(groups) and len(set(groups)) == len(groups), "duplicate prompts")
    require("base_index" in manifest, "declare base_index as null or author index")
    base = manifest["base_index"]
    direct = [g["index"] for g in manifest["groups"] if "variant" not in g]
    extras = manifest.get("supplements", {})
    require(all(isinstance(reason, str) and reason.strip() for reason in extras.values()), "document modifier-only words")
    require(direct == [i for i in range(1, len(src["published"]) + 1) if str(i) not in extras], "missing or reordered author groups")
    require(
        base is None or (type(base) is int and base in direct and str(manifest.get("base_evidence", "")).strip()),
        "base needs evidence",
    )

    exclusions = manifest.get("description_exclusions", {})
    for phrase in description_blocks(info):
        if phrase not in groups and phrase not in src["published"]:
            why = exclusions.get(phrase)
            require(isinstance(why, str) and why.strip(), f"unresolved description candidate: {phrase}")
    return groups
