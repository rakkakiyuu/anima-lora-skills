"""Compare one specified outfit across views using human annotations and paired images."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_review import audit, require


def compare(data, root):
    require(set(data["candidates"]) == {"teacher", "target"}, "expected teacher and target")
    require(len(data["required"]) == 1, "one character per comparison")
    cases = next(iter(data["required"].values()))
    require("default" in cases, "include the specified default outfit")
    for checks in cases.values():
        require({"identity", "outfit", "leak_free"} <= set(checks), "missing required checks")
    report = audit(data, root)
    for result in report["results"].values():
        require(not result["pending"], str(result["pending"]))
    counts = {}
    digests = set()
    failed = []
    for name, rows in data["candidates"].items():
        counts[name] = dict.fromkeys(cases, 0)
        for row in rows:
            digest = hashlib.sha256((root / row["image"]).read_bytes()).digest()
            require(digest not in digests, "duplicate comparison image")
            digests.add(digest)
            checks = row["checks"]
            if checks["identity"] != "pass":
                failed.append(f'{name} identity {row["case"]} seed {row["seed"]}')
            if all(v == "pass" for v in checks.values()):
                counts[name][row["case"]] += 1
    total = len(data["seeds"])
    results = {}
    for case in cases:
        teacher, target = counts["teacher"][case], counts["target"][case]
        for name in ("teacher", "target"):
            if counts[name][case] != total:
                failed.append(f"{name} {case}")
        status = "pass" if teacher == target == total else "fail"
        results[case] = dict(teacher=teacher, target=target, status=status)
    return dict(status="fail" if failed else "pass", seeds_per_case=total, cases=results, failed=failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    try:
        data = json.loads(args.review.read_text(encoding="utf-8-sig"))
        result = compare(data, args.review.parent)
    except (KeyError, TypeError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    if result["failed"]:
        print(result["failed"], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
