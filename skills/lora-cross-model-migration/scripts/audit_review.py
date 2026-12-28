"""Audit a declared visual review matrix. This tool never infers image quality."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image


def require(condition, message):
    if not condition:
        raise ValueError(message)


def names(values):
    return all(isinstance(v, str) and v.strip() for v in values)


def audit(document, root):
    required = document["required"]
    seeds = document["seeds"]
    candidates = document["candidates"]
    require(isinstance(required, dict) and required and names(required), "declare groups")
    require(isinstance(candidates, dict) and candidates and names(candidates), "declare candidates")
    require(isinstance(seeds, list) and all(type(s) is int for s in seeds)
            and len(set(seeds)) == len(seeds) >= 2, "use at least two distinct seeds")
    expected = {}
    for group, cases in required.items():
        require(isinstance(cases, dict) and cases and names(cases), "empty case list")
        for case, checks in cases.items():
            require(isinstance(checks, list) and checks and names(checks)
                    and len(set(checks)) == len(checks), "invalid required checks")
            for seed in seeds:
                expected[group, case, seed] = checks

    results = {}
    for candidate, rows in candidates.items():
        require(isinstance(rows, list), "expected review rows")
        seen, digests = set(), set()
        failed, pending = [], []
        for row in rows:
            key = (row["group"], row["case"], row["seed"])
            require(type(key[2]) is int and key in expected and key not in seen,
                    f"unexpected or duplicate observation: {key}")
            seen.add(key)
            path = (root / row["image"]).resolve()
            if not path.is_file():
                pending.append(f"missing image {key}")
            else:
                with Image.open(path) as img:
                    img.verify()
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest in digests:
                    pending.append(f"duplicate image {key}")
                digests.add(digest)
            checks = row["checks"]
            require(isinstance(checks, dict) and set(checks) <= set(expected[key]),
                    f"unexpected checks at {key}")
            for check in expected[key]:
                value = checks.get(check, "unknown")
                require(value in ("pass", "fail", "unknown", "occluded"), "invalid check value")
                if value == "fail":
                    failed.append(f"{key} {check}")
                elif value != "pass":
                    pending.append(f"{key} {check}: {value}")
        pending.extend(f"missing {k}" for k in expected if k not in seen)
        status = "fail" if failed else "review" if pending else "pass"
        results[candidate] = dict(status=status, failed=failed, pending=pending)
    return dict(required_rows=len(expected), results=results,
                eligible=[k for k, v in results.items() if v["status"] == "pass"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    try:
        result = audit(json.loads(args.review.read_text(encoding="utf-8-sig")), args.review.parent)
    except (KeyError, TypeError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    if not result["eligible"]:
        print("review required: missing evidence or failed criteria", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
