"""Compare frozen migration runs and optional evaluation plans without loading weights."""
import argparse
import hashlib
import json
from pathlib import Path


def differences(left, right):
    return sorted(key for key in left.keys() | right.keys()
                  if key not in left or key not in right or left[key] != right[key])


def fingerprints(run, suffix):
    result = {}
    for path in (run / "dataset").glob("*" + suffix):
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        result[path.name] = h.hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs=2, type=Path)
    parser.add_argument("--eval", nargs=2, type=Path, metavar=("OLD", "NEW"))
    args = parser.parse_args()
    report = {"unavailable": []}
    for name, ext in (("images", ".png"), ("captions", ".txt")):
        sources = [fingerprints(run, ext) for run in args.runs]
        if all(sources):
            old, new = sources
            report[name] = differences(old, new)
            report[name + "_counts"] = {
                "added": len(new.keys() - old.keys()),
                "removed": len(old.keys() - new.keys()),
                "modified": sum(old[k] != new[k] for k in old.keys() & new.keys()),
                "unchanged": sum(old[k] == new[k] for k in old.keys() & new.keys()),
            }
        else:
            report["unavailable"].append(name)
    parts = [("training", args.runs, "training-mode.json")]
    for key in ("teacher", "cand", "ood"):
        parts.append((key, args.eval, key + "_plan.json"))
    for key, dirs, filename in parts:
        if not dirs or not all((folder / filename).is_file() for folder in dirs):
            report["unavailable"].append(key)
            continue
        plans = [json.loads((folder / filename).read_text(encoding="utf-8-sig")) for folder in dirs]
        if key == "training":
            report[key] = differences(*plans)
            continue
        rows = [{r["name"]: r for r in plan.pop("rows")} for plan in plans]
        report[key] = {"settings": differences(*plans), "rows": {
            name: differences(rows[0].get(name, {}), rows[1].get(name, {}))
            for name in differences(*rows)}}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
