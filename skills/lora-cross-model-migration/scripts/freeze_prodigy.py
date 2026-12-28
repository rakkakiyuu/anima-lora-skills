"""Freeze a curated multi-artist teacher dataset into a Pure-DiT Prodigy Anima training run."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from training_plan import teacher_gate
from groups import expand, inspect, put, read

ARTISTS_JSON = Path(__file__).resolve().parent.parent / "references" / "danbooru_artists.json"

# Tags that must never pollute Layer 1 inference triggers (curation.json -> extras)
FORBIDDEN_EXTRAS = frozenset({
    "1girl", "solo", "1boy", "2girls", "multiple girls",
    "masterpiece", "best quality", "highres", "score_7", "absurdres",
    "simple background", "white background", "grey background", "gray background",
    "indoors", "outdoors", "sunlit room", "soft lighting", "warm lighting", "bokeh",
    "full body", "cowboy shot", "upper body", "lower body", "head out of frame", "portrait", "close-up",
    "face focus", "foot focus", "back", "thighs", "legs", "feet",
    "standing", "contrapposto", "leaning forward", "sitting", "sitting on chair",
    "walking", "running", "jumping", "kneeling", "seiza", "wariza", "squatting",
    "lying", "on side", "on stomach", "crossed legs", "hugging own legs", "tilted head", "finger to mouth", "hands on own hips",
    "straight-on", "from side", "profile", "from above", "high angle", "from below", "low angle",
    "dutch angle", "from behind", "looking back",
    "looking at viewer", "smile", "open mouth", "closed mouth", "blush",
})


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def dedupe_tags(tags: list[str]) -> list[str]:
    seen = set()
    out = []
    for raw in tags:
        t = raw.strip()
        if not t:
            continue
        key = t.lower()
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out


def split_tags(prompt: str) -> list[str]:
    return [t.strip() for t in prompt.split(",") if t.strip()]


def _known_artists() -> set[str]:
    if not ARTISTS_JSON.is_file():
        return set()
    items = read(ARTISTS_JSON)
    out = set()
    for it in items:
        for k in ("danbooru_tag", "prompt_tag"):
            v = str(it.get(k, "") or "").strip().lower()
            if v:
                out.add(v)
    return out


def validate_extras(gi: int, extra_tags: list[str], artist_set: set[str]) -> None:
    for t in extra_tags:
        tl = t.lower()
        if tl in FORBIDDEN_EXTRAS or tl in artist_set:
            raise ValueError(f"Group {gi} extras contains forbidden non-clothing/artist tag: {t!r}")


def main() -> None:
    p = argparse.ArgumentParser(description="Freeze curated multi-artist teacher images into an Anima Prodigy run directory.")
    p.add_argument("teacher_dir", type=Path, help="Rendered teacher directory containing requests.json and *.png/*.json")
    p.add_argument("author", type=Path, help="author.json defining verbatim author groups")
    p.add_argument("curation", type=Path, help="curation.json (quota/reject or keep, framing_override, extras, optional row_extras/row_omit)")
    p.add_argument("out_dir", type=Path, help="New run directory to create (must not exist)")
    a = p.parse_args()

    req_path = a.teacher_dir / "requests.json"
    if not req_path.exists():
        raise FileNotFoundError(f"Missing {req_path}")
    plan = read(req_path)
    allow_custom = bool(plan.get("allow_custom_weight", False))
    if not plan.get("teacher") or (not allow_custom and float(plan.get("weight", 0)) != 0.8):
        raise ValueError("Teacher dataset must be rendered with teacher=true and weight=0.8 (unless allow_custom_weight=true)")

    src = inspect(Path(plan["lora"]))
    manifest = read(a.author)
    author_words = expand(src, manifest)
    teacher_gate(manifest, len(author_words))
    cur = read(a.curation)
    artist_set = _known_artists()

    # Layer 1: verbatim author prompt + verified incremental garment/color details
    extras_map = {int(k): list(v) for k, v in (cur.get("extras") or {}).items()}
    layer1_groups = []
    for gi, author_prompt in enumerate(author_words, 1):
        base_tags = split_tags(author_prompt)
        extra_tags = [t.strip() for t in extras_map.get(gi, []) if isinstance(t, str) and t.strip()]
        validate_extras(gi, extra_tags, artist_set)
        merged = dedupe_tags(base_tags + extra_tags)
        prompt = ", ".join(merged)
        if merged[:len(base_tags)] != base_tags:
            raise ValueError(f"Group {gi} Layer 1 prompt lost verbatim author prefix")
        layer1_groups.append({
            "group": gi,
            "author_prompt": author_prompt,
            "extras": [t for t in merged if t.lower() not in {x.lower() for x in base_tags}],
            "prompt": prompt,
            "tags": merged,
        })

    rows = plan["rows"]
    by_name = {r["name"]: r for r in rows}
    framing_override = cur.get("framing_override") or {}
    front_floor = cur.get("min_front_full", 0)
    if type(front_floor) is not int or front_floor < 0:
        raise ValueError("min_front_full must be a nonnegative integer")
    angles = cur.get("angle_override") or {}
    def front_full(n):
        row = by_name[n]
        return (framing_override.get(n, row.get("framing")) == "full body"
                and angles.get(n, row.get("angle")) == "straight-on")

    row_extras_map = cur.get("row_extras") or {}
    row_omit_map = cur.get("row_omit") or {}

    if "keep" in cur:
        selected_names = list(cur["keep"])
        for n in selected_names:
            if n not in by_name:
                raise ValueError(f"Unknown image name in keep: {n}")
    else:
        reject = set(cur.get("reject") or [])
        for n in reject:
            if n not in by_name:
                raise ValueError(f"Unknown image name in reject: {n}")
        quota = int(cur.get("quota", 16))
        if quota < 8:
            raise ValueError("Quota per group must be >= 8")
        per_group = defaultdict(list)
        for r in rows:
            if r["name"] not in reject:
                per_group[r["group"]].append(r["name"])
        selected_names = []
        for gi in range(1, len(author_words) + 1):
            avail = per_group[gi]
            if len(avail) < quota:
                raise ValueError(f"Group {gi} only has {len(avail)} surviving images, fewer than quota={quota}")
            if len(avail) > quota:
                # Trim surplus from the largest framing bucket while preserving rare angles & landscape/square aspects
                keep_list = list(avail)
                while len(keep_list) > quota:
                    f_counts = Counter(
                        framing_override.get(nm, by_name[nm].get("framing", "")) for nm in keep_list
                    )
                    largest_framing = f_counts.most_common(1)[0][0]
                    fa_counts = Counter(
                        (framing_override.get(nm, by_name[nm].get("framing", "")), by_name[nm].get("angle", ""))
                        for nm in keep_list
                    )
                    asp_counts = Counter(
                        "land" if by_name[nm]["width"] > by_name[nm]["height"]
                        else ("port" if by_name[nm]["height"] > by_name[nm]["width"] else "sq")
                        for nm in keep_list
                    )
                    cand_idxs = [
                        idx for idx, nm in enumerate(keep_list)
                        if framing_override.get(nm, by_name[nm].get("framing", "")) == largest_framing
                    ]
                    if sum(map(front_full, keep_list)) <= front_floor:
                        cand_idxs = [i for i in cand_idxs if not front_full(keep_list[i])]
                        if not cand_idxs:
                            cand_idxs = [i for i, name in enumerate(keep_list) if not front_full(name)]
                            if not cand_idxs:
                                raise ValueError("Quota too small for front full coverage")
                    drop_idx = max(
                        cand_idxs,
                        key=lambda idx: (
                            0 if by_name[keep_list[idx]].get("angle", "") == "straight-on" else 1,
                            fa_counts[(framing_override.get(keep_list[idx], by_name[keep_list[idx]].get("framing", "")), by_name[keep_list[idx]].get("angle", ""))],
                            asp_counts[
                                "land" if by_name[keep_list[idx]]["width"] > by_name[keep_list[idx]]["height"]
                                else ("port" if by_name[keep_list[idx]]["height"] > by_name[keep_list[idx]]["width"] else "sq")
                            ],
                            idx,
                        ),
                    )
                    keep_list.pop(drop_idx)
                avail = keep_list
            selected_names.extend(avail)

    # Enforce uniform quota across all groups
    counts: defaultdict[int, int] = defaultdict(int)
    for n in selected_names:
        counts[by_name[n]["group"]] += 1
    if set(counts.keys()) != set(range(1, len(author_words) + 1)):
        raise ValueError(f"Missing groups in selection: {dict(counts)}")
    if len(set(counts.values())) != 1:
        raise ValueError(f"Non-uniform per-group counts (all groups must share identical quota): {dict(counts)}")
    quota = next(iter(counts.values()))
    if len(set(selected_names)) != len(selected_names):
        raise ValueError("Duplicate image in selection")
    for gi in counts:
        coverage = sum(front_full(n) for n in selected_names if by_name[n]["group"] == gi)
        if coverage < front_floor:
            raise ValueError(f"Group {gi}: {coverage} front full views, requested {front_floor}")


    out = a.out_dir.resolve()
    if out.exists():
        raise FileExistsError(f"Output run directory already exists: {out}")
    # Check all selected render records before creating a partially frozen run.
    for name in selected_names:
        row = by_name[name]
        record = read(a.teacher_dir / f"{name}.json")
        strength = float(row.get("weight", plan.get("weight", 0.8)))
        loaders = [node["inputs"] for node in record.get("graph", {}).values()
                   if node.get("class_type") == "LoraLoader"
                   and node["inputs"].get("lora_name") == Path(plan["lora"]).name]
        if len(loaders) != 1 or any(loaders[0].get(key) != strength for key in ("strength_model", "strength_clip")):
            raise ValueError(f"Teacher strength mismatch or missing loader evidence on {name}")
        expected = {"seed": int(row["seed"]), "prompt": row["prompt"],
                    "negative": row.get("negative", plan.get("negative", "")),
                    "lora_sha256": src["sha256"]}
        for field, value in expected.items():
            if record.get(field) != value:
                raise ValueError(f"Teacher plan mismatch on {name}: {field}")
    ds_dir = out / "dataset"
    ds_dir.mkdir(parents=True)

    ledger = []
    seen_hashes = set()
    unique_artists = set()
    for n in selected_names:
        r = by_name[n]
        gi = r["group"]
        img_path = a.teacher_dir / f"{n}.png"
        meta_path = a.teacher_dir / f"{n}.json"
        body = img_path.read_bytes()
        rec = read(meta_path)
        h = sha256_bytes(body)
        if rec["sha256"] != h or rec["lora_sha256"] != src["sha256"]:
            raise ValueError(f"Hash mismatch on {n}")
        if h in seen_hashes:
            raise ValueError(f"Duplicate image content on {n}")
        seen_hashes.add(h)
        with Image.open(io.BytesIO(body)) as im:
            w, ht = im.size
            if (w, ht) != (r["width"], r["height"]):
                raise ValueError(f"Resolution mismatch on {n}: {(w, ht)} != {(r['width'], r['height'])}")

        # Layer 2: Layer 1 (with optional per-row omit/extras for Dual-Track / Identity-Only) + scene + unique artist_tag
        framing = framing_override.get(n, r["framing"])
        bg_tags = split_tags(r.get("bg", ""))
        artist_tag = (r.get("artist_tag") or "").strip()
        if artist_tag:
            unique_artists.add(artist_tag)

        omit_set = {t.strip().lower() for t in (r.get("omit_tags") or []) + (row_omit_map.get(n) or []) if str(t).strip()}
        extra_row_tags = [str(t).strip() for t in (r.get("extra_tags") or []) + (row_extras_map.get(n) or []) if str(t).strip()]

        l1_tags = [t for t in split_tags(layer1_groups[gi - 1]["prompt"]) if t.lower() not in omit_set]
        pose_parts: list[str] = []
        for p in (framing, r.get("body", ""), r.get("arm", ""), angles.get(n, r.get("angle", ""))):
            pose_parts.extend(split_tags(str(p)))
        scene_parts = extra_row_tags + pose_parts + bg_tags + ([artist_tag] if artist_tag else [])
        caption_tags = dedupe_tags(l1_tags + scene_parts)
        caption = ", ".join(caption_tags)

        put(ds_dir / f"{n}.png", body)
        put(ds_dir / f"{n}.txt", caption.encode("utf-8"))
        ledger.append({
            "name": n,
            "group": gi,
            "seed": r["seed"],
            "teacher_strength": r.get("weight", plan.get("weight", 0.8)),
            "sha256": h,
            "size": [w, ht],
            "framing": framing,
            "bg": r.get("bg", ""),
            "artist_tag": artist_tag,
            "caption": caption,
        })

    toml = (
        "[general]\n"
        "resolution = [896, 896]\n"
        "enable_bucket = true\n"
        "bucket_no_upscale = true\n"
        "bucket_reso_steps = 32\n"
        "min_bucket_reso = 512\n"
        "max_bucket_reso = 1152\n"
        'caption_extension = ".txt"\n'
        "shuffle_caption = false\n"
        "caption_dropout_rate = 0.05\n"
        "\n"
        "[[datasets]]\n"
        "batch_size = 1\n"
        "[[datasets.subsets]]\n"
        "num_repeats = 1\n"
        f"image_dir = {json.dumps(ds_dir.as_posix())}\n"
    )
    put(out / "dataset.toml", toml.encode("utf-8"))
    put(out / "author-source.json", src)
    put(out / "author-groups.json", manifest)
    put(out / "groups.json", {
        "style_strategy": "multi_artist_danbooru",
        "unique_artists": len(unique_artists),
        "quota_per_group": quota,
        "total_images": len(ledger),
        "groups": layer1_groups,
    })
    put(out / "ledger.json", ledger)
    print(f"Frozen {len(ledger)} images ({len(layer1_groups)} groups x {quota}/group, {len(unique_artists)} unique artists) -> {out}")


if __name__ == "__main__":
    main()
