"""Check human/vision-reviewed evidence, never infer visibility from caption absence."""
import argparse
import json
from pathlib import Path
import re
import sys


def review(run, item):
    group = item["group"]
    region, name = item["region"], item["feature"]
    if not isinstance(group, int) or group < 1 or not region.strip() or not name.strip():
        raise ValueError("Specify a positive group, region and feature")
    stable = item["source"] == "stable"
    if item["source"] not in ("stable", "variant", "uncertain"):
        raise ValueError("Unknown source stability")
    names = item["visible"]
    if not isinstance(names, list) or len(names) != len(set(names)):
        raise ValueError("Use a list of unique visible image stems")
    aliases = {tag.strip().casefold() for tag in item.get("prompts", []) if tag.strip()}
    hits = 0
    for stem in names:
        if not re.fullmatch(r"[\w.-]+", stem) or stem in (".", ".."):
            raise ValueError("Invalid image stem")
        prefix = re.match(r"g(\d+)_", stem)
        if prefix and int(prefix[1]) != group:
            raise ValueError(f"Wrong group for {stem}")
        caption = (run / "dataset" / (stem + ".txt")).read_text(encoding="utf-8-sig")
        tags = {tag.strip().casefold() for tag in caption.split(",")}
        hits += bool(aliases & tags)
    results = item["results"]
    if not isinstance(results, dict) or set(results.values()) - {"present", "missing", "occluded", "uncertain"}:
        raise ValueError("Invalid observation")
    missing = [key for key, value in results.items() if value == "missing"]
    visible = len(missing) + list(results.values()).count("present")
    issues = []
    if stable and not names:
        issues.append("no visible training examples")
    if stable and not visible:
        issues.append("no visible evaluation examples")
    if stable and missing:
        issues.append("missing in " + ", ".join(missing))
    if stable and "uncertain" in results.values():
        issues.append("uncertain result")
    return dict(group=group, region=region, feature=name, source=item["source"],
                visible_training=len(names), tag_matches=hits if aliases else None,
                visible_results=visible, missing=missing, review=issues)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("features", type=Path)
    args = parser.parse_args()
    items = json.loads(args.features.read_text(encoding="utf-8-sig"))
    if not isinstance(items, list) or not items:
        parser.error("Provide at least one reviewed feature")
    rows = [review(args.run, item) for item in items]
    print(json.dumps(rows, indent=2))
    for row in rows:
        if row["review"]:
            print(row["feature"], *row["review"], file=sys.stderr)
    return int(any(row["review"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
