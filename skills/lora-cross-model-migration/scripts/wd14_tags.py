"""Run offline WD14 tagger on a candidate/dataset folder and summarize >=50% consensus per-group tags missing from author prompts."""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from config import get_path, load_config

IGNORE = {
    "1girl", "solo", "looking at viewer", "simple background", "white background", "grey background",
    "full body", "cowboy shot", "upper body", "lower body", "head out of frame", "close-up", "face focus", "foot focus", "back",
    "standing", "contrapposto", "leaning forward", "sitting", "sitting on chair", "walking", "running", "jumping",
    "kneeling", "seiza", "wariza", "squatting", "lying", "on side", "on stomach", "crossed legs", "hugging own legs",
    "tilted head", "finger to mouth", "hands on own hips", "from behind", "looking back", "from below", "low angle", "high angle",
    "smile", "open mouth", "closed mouth", "blush", "looking to the side", "profile", "from side",
    "medium breasts", "small breasts", "large breasts", "breasts", "bare shoulders", "collarbone",
    "cleavage", "thighs", "navel", "midriff", "armpits", "arms up", "hand on hip", "hand on own hip",
    "waving", "salute", "v", "thumbs up", "pointing", "bangs", "hair between eyes", "sidelocks",
    "very long hair", "floating hair", "spread arms", "outstretched arm", "arms behind back",
    "crossed arms", "hand up", "one eye closed", "parted lips", "grin", ":d", ":o", "portrait",
    "dutch angle", "from above", "1boy", "multiple girls", "virtual youtuber",
}


def main() -> None:
    cfg = load_config()
    py = get_path(cfg, "python_venv", required=True)
    repo = get_path(cfg, "sd_scripts_dir", required=True)
    model_dir = get_path(cfg, "wd14_models_dir", required=True)

    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, help="Folder containing gXX_YY.png images")
    p.add_argument("author", type=Path, help="author.json (with groups)")
    p.add_argument("output", type=Path, help="Output wd14-summary.json")
    p.add_argument("--threshold", type=float, default=0.50, help="Min group hit ratio (default 0.50)")
    a = p.parse_args()

    # Do NOT inject extra_site_dir here: extra_site_dir belongs to python_train and may have a different Python ABI.
    env = dict(
        os.environ,
        PYTHONPATH=str(repo),
        HF_HUB_OFFLINE="1",
        PYTHONIOENCODING="utf-8",
    )
    cmd = [
        str(py), "-B", str(repo / "finetune" / "tag_images_by_wd14_tagger.py"),
        str(a.folder.resolve()),
        "--repo_id", "SmilingWolf/wd-v1-4-convnext-tagger-v2",
        "--model_dir", str(model_dir),
        "--onnx", "--batch_size", "1",
        "--general_threshold", "0.40", "--character_threshold", "0.75",
        "--remove_underscore", "--caption_extension", ".wd14", "--caption_separator", ", ",
    ]
    res = subprocess.run(cmd, cwd=repo, env=env)
    if res.returncode != 0:
        sys.exit(res.returncode)

    author = json.loads(a.author.read_bytes())
    groups = author["groups"]
    summary = {}
    for gi, g in enumerate(groups, 1):
        auth = {t.strip().lower() for t in g["text"].split(",")}
        files = sorted(a.folder.glob(f"g{gi:02d}_*.wd14"))
        if not files:
            print(f"WARNING: G{gi:02d} matched 0 .wd14 files in {a.folder}", file=sys.stderr)
        cnt: collections.Counter[str] = collections.Counter()
        for f in files:
            tags = [t.strip().lower() for t in f.read_text(encoding="utf-8").split(",") if t.strip()]
            for t in set(tags):
                if t not in auth and t not in IGNORE:
                    cnt[t] += 1
        min_hits = max(1, int(len(files) * a.threshold + 0.999))
        top = [(t, c) for t, c in cnt.most_common(30) if c >= min_hits]
        summary[str(gi)] = {"images": len(files), "candidates": top}
        print(f"G{gi:02d} ({len(files)} imgs): " + ", ".join(f"{t}({c})" for t, c in top[:18]))

    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote", a.output)


if __name__ == "__main__":
    main()
