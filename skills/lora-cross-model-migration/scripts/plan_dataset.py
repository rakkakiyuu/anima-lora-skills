"""Generate a ~896px low-variance turnaround teacher plan:
- Orientation: front/back-focused + minimal side (9 front + 6 back + 3 side)
- Framing:     full-body-weighted large-subject shots (8 full body + 6 cowboy shot + 4 upper body; 0 tiny distant figures, 0 headless crops, 0 sitting-back)
- Background:  ~89% pure white/grey studio (8 white + 8 grey) + 2 minimal soft-bokeh anchors (zero background clutter)
- Style pool:  24 visually-audited Danbooru artists at default weight 0.50 (breaks style without erasing fine details)

Also emits a companion `ref_requests.json` (1 no-artist pure source-LoRA reference image per group)
so Step 3 visual curation can enforce strict intra-group low-variance consistency and verify incremental tags.
"""
from __future__ import annotations

import argparse
import itertools
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from config import load_config
from training_plan import check_targets
from groups import expand, inspect, put, read

DEFAULT_ARTISTS = Path(__file__).resolve().parent.parent / "references" / "danbooru_artists.json"

QUALITY = "masterpiece, best quality, highres"
REF_QUALITY = "masterpiece, best quality, highres, clean lineart, balanced lighting, natural colors, 1girl, solo"
# Non-explicit SFW + large-subject framing guard (no tiny figures, no clipped heads, no prudish garment suppression)
NEG_BASE = (
    "nsfw, nude, explicit, nipples, pussy, genitals, bad anatomy, extra limbs, extra people, 2girls, multiple girls, "
    "collage, watermark, text, monochrome, greyscale, comic, 4koma, chibi, blurry"
)
NEG_FULL = NEG_BASE + ", cropped, out of frame, head out of frame, cropped head, cropped legs, missing feet, distant, wide shot, small figure"
NEG_MID = NEG_BASE + ", full body, feet, head out of frame, cropped head, distant, wide shot, small figure"
NEG_UPPER = NEG_BASE + ", full body, legs, feet, head out of frame, cropped head, distant, wide shot, small figure"


def build_pool() -> list[tuple[str, str, str]]:
    # Ultra-clean low-deformation static poses to minimize intra-group outfit variance
    bodies = ("standing|contrapposto|sitting|sitting on chair").split("|")
    arms = (
        "arms at sides|hand on own hip|hands on own hips|arms behind back|crossed arms|waving|salute|"
        "arm up|hand up|hand on own cheek|finger to mouth|thumbs up|v|heart hands|index finger raised|"
        "holding own hair|own hands together|pointing|tilted head|looking at viewer"
    ).split("|")
    views = ("straight-on|from side|from behind, looking back").split("|")
    out = []
    for b, a, v in itertools.product(bodies, arms, views):
        if b.startswith("sitting") and a in ("arms behind back", "arms at sides", "hand on own hip", "hands on own hips"):
            continue
        if v == "from side" and a in ("heart hands", "crossed arms", "own hands together"):
            continue
        if v == "from behind, looking back" and a in ("heart hands", "crossed arms", "own hands together", "hand on own cheek", "finger to mouth"):
            continue
        out.append((b, a, v))
    return out


def neg_for(framing: str, bg: str = "") -> str:
    if framing.startswith("full body"):
        neg = NEG_FULL
    elif framing.startswith("cowboy shot"):
        neg = NEG_MID
    elif framing.startswith("upper body"):
        neg = NEG_UPPER
    else:
        neg = NEG_BASE
    if bg.startswith("simple background"):
        neg += ", colored background, border, frame"
    return neg


# 18 low-variance, large-subject turnaround slots per group (curate cleanest 15..16/group, identical quota):
# Format: (slot_id, framing, (width, height), bg, body_choices, view_choices, arm_choices)
# - Orientation: 9 front (50%) + 6 back (33%) + 3 side (17%)
# - Framing:     8 full body (4F+3B+1S) + 6 cowboy shot (3F+2B+1S) + 4 upper body (2F+1B+1S)
#                Full-body-weighted so skirts/hems/anchors/trailing ribbons/legwear stay well-supervised (eliminates dead sitting-back slot)
# - Background:  8 white studio + 8 grey studio + 2 minimal soft-bokeh (89% studio, zero furniture/text clutter)
# - Buckets:     8x(768x1024) + 6x(832x960) + 3x(896x896) + 1x(1024x768)
SLOTS = [
    # Full body (8): 4 front + 3 back + 1 side — tall vertical large-subject anchors for full silhouette & lower-body micro-details
    (1,  "full body",         (768, 1024), "simple background, grey background",  ("standing",),                   ("straight-on",),               ("arms at sides", "hand on own hip", "hands on own hips", "waving", "v", "salute")),
    (2,  "full body",         (768, 1024), "simple background, white background", ("standing", "contrapposto"),    ("straight-on",),               ("arms behind back", "hand on own hip", "pointing", "thumbs up", "holding own hair", "arm up")),
    (3,  "full body",         (768, 1024), "simple background, grey background",  ("standing", "contrapposto"),    ("straight-on",),               ("crossed arms", "own hands together", "index finger raised", "salute", "waving", "v")),
    (4,  "full body",         (768, 1024), "simple background, white background", ("standing",),                   ("straight-on",),               ("hands on own hips", "arms at sides", "tilted head", "looking at viewer", "holding own hair", "waving")),
    (5,  "full body, back",   (768, 1024), "simple background, white background", ("standing",),                   ("from behind, looking back",), ("arms at sides", "hand on own hip", "arms behind back", "holding own hair", "waving")),
    (6,  "full body, back",   (768, 1024), "simple background, grey background",  ("standing",),                   ("from behind, looking back",), ("arms behind back", "hand on own hip", "arms at sides", "holding own hair", "tilted head")),
    (7,  "full body, back",   (768, 1024), "simple background, white background", ("standing",),                   ("from behind, looking back",), ("arms at sides", "tilted head", "waving", "hand on own hip", "holding own hair")),
    (8,  "full body",         (768, 1024), "simple background, grey background",  ("standing", "contrapposto"),    ("from side",),                 ("hand on own hip", "holding own hair", "waving", "v", "salute", "arm up")),
    # Cowboy shot (6): 3 front + 2 back + 1 side — thigh-up large-subject core (standing back views replace low-yield sitting-back)
    (9,  "cowboy shot",       (832, 960),  "simple background, white background", ("standing",),                   ("straight-on",),               ("hands on own hips", "hand on own hip", "index finger raised", "v", "pointing", "waving")),
    (10, "cowboy shot",       (832, 960),  "simple background, grey background",  ("standing", "contrapposto"),    ("straight-on",),               ("hand on own hip", "crossed arms", "arms behind back", "salute", "thumbs up", "own hands together")),
    (11, "cowboy shot",       (1024, 768), "indoors, soft lighting, bokeh",       ("sitting", "sitting on chair"), ("straight-on",),               ("looking at viewer", "holding own hair", "hand on own cheek", "v", "tilted head")),
    (12, "cowboy shot, back", (832, 960),  "simple background, white background", ("standing",),                   ("from behind, looking back",), ("arms behind back", "hand on own hip", "arms at sides", "holding own hair", "waving")),
    (13, "cowboy shot, back", (832, 960),  "simple background, grey background",  ("standing",),                   ("from behind, looking back",), ("arms at sides", "tilted head", "holding own hair", "hand on own hip", "waving")),
    (14, "cowboy shot",       (832, 960),  "simple background, white background", ("standing", "contrapposto"),    ("from side",),                 ("hand on own hip", "holding own hair", "waving", "v", "salute", "arm up")),
    # Upper body (4): 2 front + 1 back + 1 side — large-subject head/headdress/collar/sleeves/back-bow without head-clipping
    (15, "upper body",        (896, 896),  "simple background, white background", ("standing",),                   ("straight-on",),               ("hand on own cheek", "finger to mouth", "v", "salute", "heart hands", "tilted head")),
    (16, "upper body",        (832, 960),  "indoors, soft lighting, bokeh",       ("standing", "sitting"),         ("straight-on",),               ("hand on own cheek", "holding own hair", "v", "tilted head", "looking at viewer")),
    (17, "upper body, back",  (896, 896),  "simple background, grey background",  ("standing",),                   ("from behind, looking back",), ("arms behind back", "hand on own hip", "holding own hair", "arms at sides")),
    (18, "upper body",        (896, 896),  "simple background, grey background",  ("standing", "sitting"),         ("from side",),                 ("looking at viewer", "holding own hair", "hand on own cheek", "v", "tilted head")),
]


def sig(framing: str, b: str, a: str, v: str) -> tuple[str, str, str, str]:
    return (framing, b, a, v)


def run_topup(plan_path: Path, artists_path: Path, curation_path: Path | None, slot_names: list[str], seed_step: int) -> None:
    plan = read(plan_path)
    artists = read(artists_path)
    if not artists:
        raise ValueError(f"Empty artist pool: {artists_path}")
    all_artist_tags = [it["prompt_tag"] for it in artists]
    rows = plan["rows"]
    by_name = {r["name"]: r for r in rows}

    targets: list[str] = []
    if slot_names:
        for nm in slot_names:
            if nm not in by_name:
                raise ValueError(f"Unknown slot name in --slots: {nm}")
            targets.append(nm)
    elif curation_path is not None:
        cur = read(curation_path)
        reject = set(cur.get("reject") or [])
        quota = int(cur.get("quota", 15))
        per_group: dict[int, list[str]] = defaultdict(list)
        for r in rows:
            per_group[int(r["group"])].append(r["name"])
        for gi in sorted(per_group):
            g_rows = per_group[gi]
            g_rej = [nm for nm in g_rows if nm in reject]
            surviving = len(g_rows) - len(g_rej)
            if surviving < quota:
                targets.extend(g_rej)
        if not targets:
            print(f"All groups already meet quota={quota}; nothing to top up.")
            return
    else:
        raise ValueError("--topup requires either --curation <curation.json> or --slots <name...>")

    aw = float(plan.get("artist_weight", 0.50))
    aw_str = f"{aw:.2f}".rstrip("0").rstrip(".")
    used_by_group: dict[int, set[str]] = defaultdict(set)
    for r in rows:
        used_by_group[int(r["group"])].add(r.get("artist_tag", ""))

    rerolled = []
    for nm in targets:
        r = by_name[nm]
        gi = int(r["group"])
        old_seed = int(r["seed"])
        new_seed = old_seed + seed_step
        old_art = r.get("artist_tag", "")
        unused = [t for t in all_artist_tags if t not in used_by_group[gi]]
        if unused:
            # Pick deterministically from unused artists in this group so style diversity stays 1:1
            new_art = unused[(new_seed + gi) % len(unused)]
        else:
            idx = all_artist_tags.index(old_art) if old_art in all_artist_tags else 0
            new_art = all_artist_tags[(idx + 1) % len(all_artist_tags)]
        used_by_group[gi].add(new_art)

        r["seed"] = new_seed
        r["artist_tag"] = new_art
        prompt = r["prompt"]
        suffix = f"({new_art}:{aw_str})"
        if old_art:
            pat = re.compile(r"\(" + re.escape(old_art) + r":[^)]+\)\s*$")
            if pat.search(prompt):
                prompt = pat.sub(lambda _m: suffix, prompt)
            else:
                prompt = f"{prompt}, {suffix}"
        r["prompt"] = prompt
        rerolled.append((nm, old_seed, new_seed, old_art, new_art))

    plan["unique_artists_used"] = len({r.get("artist_tag", "") for r in rows if r.get("artist_tag")})
    put(plan_path, plan)
    print(f"Topped up {len(rerolled)} slot(s) in {plan_path}:")
    for nm, s0, s1, a0, a1 in rerolled:
        print(f"  {nm}: seed {s0} -> {s1} | artist {a0!r} -> {a1!r}")
    print("Next: re-run render.py (untouched slots are skipped automatically), then refresh sheet.py & wd14_tags.py.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("source", nargs="?", type=Path, help="Original SDXL/Illustrious/Pony LoRA .safetensors")
    p.add_argument("author", nargs="?", type=Path, help="author.json defining verbatim author groups")
    p.add_argument("output", nargs="?", type=Path, help="Output requests.json")
    p.add_argument("--seed", type=int, default=4200000)
    p.add_argument("--subject", default="1girl, solo")
    p.add_argument("--compare-strength", type=float, default=0.8, help="Paired teacher comparison, within author guidance")
    p.add_argument("--strength", type=float, default=1.0, help="Teacher starting point. Override after checking the source and paired renders.")
    p.add_argument("--per-group", type=int, default=18, choices=range(12, 19), metavar="12..18")
    p.add_argument("--artists", type=Path, default=DEFAULT_ARTISTS, help="Curated Danbooru artist JSON list")
    p.add_argument("--artist-weight", type=float, default=0.50, help="Post-placed artist tag weight (default 0.50)")
    p.add_argument("--ref-output", type=Path, default=None, help="Path for no-artist reference plan (default: sibling ref_requests.json)")
    p.add_argument("--no-ref", action="store_true", help="Skip generating companion no-artist ref_requests.json")
    p.add_argument("--topup", type=Path, default=None, help="Existing requests.json to reroll rejected/shortfall slots in-place")
    p.add_argument("--curation", type=Path, default=None, help="With --topup: auto-reroll rejected slots of groups below quota")
    p.add_argument("--slots", nargs="+", default=[], help="With --topup: explicit slot names (e.g. g03_s04 g03_s12) to reroll")
    p.add_argument("--seed-step", type=int, default=100000, help="Seed increment per top-up round (default 100000)")
    a = p.parse_args()

    if a.topup is not None:
        run_topup(a.topup, a.artists, a.curation, a.slots, a.seed_step)
        return

    if a.source is None or a.author is None or a.output is None:
        p.error("source, author, and output are required unless --topup is specified")

    if not 0.1 <= a.artist_weight <= 1.2:
        raise ValueError(f"--artist-weight must be in [0.1, 1.2], got {a.artist_weight}")

    if not 0 < a.compare_strength < float("inf"):
        p.error("Comparison strength must be positive and finite")
    if not 0 < a.strength < float("inf"):
        p.error("Strength must be positive and finite")
    ref_quality = REF_QUALITY.replace("1girl, solo", a.subject)
    src = inspect(a.source)
    manifest = read(a.author)
    words = expand(src, manifest)
    check_targets(manifest, len(words))
    pool = build_pool()
    artists = read(a.artists)
    if not artists:
        raise ValueError(f"Empty artist pool: {a.artists}")
    rnd = random.Random(a.seed + 17)

    slots = SLOTS[:a.per_group]
    taken = set()
    global_freq: Counter[str] = Counter()
    local_freq = [Counter() for _ in words]
    rows = []
    seed = a.seed
    artist_idx = 0
    aw_str = f"{a.artist_weight:.2f}".rstrip("0").rstrip(".")

    for slot_id, framing, (w, h), bg, b_ok, v_ok, a_ok in slots:
        for gi, phrase in enumerate(words):
            cands = [
                (b, arm, v) for (b, arm, v) in pool
                if b in b_ok and v in v_ok and (a_ok is None or arm in a_ok)
                and sig(framing, b, arm, v) not in taken
            ]
            if not cands:
                cands = [
                    (b, arm, v) for (b, arm, v) in pool
                    if b in b_ok and v in v_ok and (a_ok is None or arm in a_ok)
                ]
            rnd.shuffle(cands)
            cands.sort(key=lambda x: (
                local_freq[gi][x[0]] * 3 + local_freq[gi][x[1]] * 2 + local_freq[gi][x[2]],
                global_freq[x[0]] + global_freq[x[1]] + global_freq[x[2]],
            ))
            b, arm, v = cands[0]
            taken.add(sig(framing, b, arm, v))
            for t in (b, arm, v):
                local_freq[gi][t] += 1
                global_freq[t] += 1

            art = artists[artist_idx % len(artists)]
            artist_idx += 1
            artist_tag = art["prompt_tag"]

            neg = neg_for(framing, bg)
            prompt = f"{QUALITY}, {a.subject}, {phrase}, {framing}, {b}, {arm}, {v}, {bg}, ({artist_tag}:{aw_str})"
            rows.append({
                "name": f"g{gi + 1:02d}_s{slot_id:02d}",
                "group": gi + 1,
                "slot": slot_id,
                "seed": seed,
                "width": w,
                "height": h,
                "framing": framing,
                "body": b,
                "arm": arm,
                "angle": v,
                "bg": bg,
                "artist_tag": artist_tag,
                "author_prompt": phrase,
                "prompt": prompt,
                "negative": neg,
            })
            seed += 1

    rows.sort(key=lambda r: (r["group"], r["slot"]))
    unique_artists = len({r["artist_tag"] for r in rows})
    teacher_ckpt = load_config()["teacher_checkpoint"]
    plan = {
        "teacher": True,
        "checkpoint": teacher_ckpt,
        "lora": str(a.source.resolve()),
        "weight": a.strength,
        "allow_custom_weight": a.strength != 0.8,
        "steps": 24,
        "cfg": 4.5,
        "sampler": "euler_ancestral",
        "scheduler": "normal",
        "negative": NEG_BASE,
        "artist_weight": a.artist_weight,
        "artist_pool_size": len(artists),
        "unique_artists_used": unique_artists,
        "rows": rows,
    }
    put(a.output, plan)
    print(f"Planned {len(rows)} rows ({len(words)} groups x {len(slots)}/group, artist_weight={aw_str}, {unique_artists}/{len(rows)} unique Danbooru artists) -> {a.output}")

    if not a.no_ref:
        ref_out = a.ref_output or a.output.with_name("ref_requests.json")
        ref_neg = NEG_FULL + ", colored background, border, frame"
        ref_rows = [
            {
                "name": f"ref_g{gi:02d}",
                "group": gi,
                "seed": a.seed - 1000 + gi,
                "width": 768,
                "height": 1024,
                "prompt": f"{ref_quality}, {phrase}, full body, standing, straight-on, simple background, grey background",
                "negative": ref_neg,
            }
            for gi, phrase in enumerate(words, 1)
        ]
        ref_plan = {
            "teacher": True,
            "checkpoint": teacher_ckpt,
            "lora": str(a.source.resolve()),
            "weight": a.strength,
            "allow_custom_weight": a.strength != 0.8,
            "steps": 24,
            "cfg": 4.5,
            "sampler": "euler_ancestral",
            "scheduler": "normal",
            "negative": ref_neg,
            "rows": ref_rows,
        }
        put(ref_out, ref_plan)
        # Separate probe names and seeds prevent reuse of screening images in training.
        probe_rows = []
        for ref in ref_rows:
            for slot in range(2):
                for arm, strength in enumerate(dict.fromkeys((a.compare_strength, a.strength))):
                    probe_rows.append(dict(ref, name=f"probe_g{ref['group']:02d}_s{slot+1}_w{arm+1}",
                                           seed=a.seed + 100000 + slot, weight=strength))
        probe_file = a.output.with_name("teacher_probe.json")
        put(probe_file, dict(ref_plan, allow_custom_weight=True, rows=probe_rows))
        print(f"Planned {len(probe_rows)} teacher screening images -> {probe_file}")
        print(f"Planned {len(ref_rows)} no-artist reference rows -> {ref_out}")


if __name__ == "__main__":
    main()
