"""One deterministic schedule for frozen Anima character runs (batch/repeats 1)."""
import argparse
import json
from pathlib import Path
import re


def document(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Invalid {path.name}")
    return value


def check_targets(author, n):
    """Only reference-defined outfits are eligible, even for one trigger."""
    groups = author.get("groups")
    if n < 1 or not isinstance(groups, list) or len(groups) != n or not all(isinstance(g, dict) for g in groups):
        raise ValueError("Expected matching author groups")
    if "base_index" not in author or author["base_index"] is not None:
        raise ValueError("Identity-only groups are out of scope. Require base_index=null and defined outfits.")
    targets = author.get("outfit_targets")
    if not isinstance(targets, dict) or set(targets) != {str(i) for i in range(1, n + 1)}:
        raise ValueError("Missing outfit_targets for one or more groups")
    for key, target in targets.items():
        if not isinstance(target, dict) or target.get("source") not in ("author_tags", "author_reference", "user_reference"):
            raise ValueError(f"Unsupported outfit source for group {key}")
        for field in ("reference", "structure", "colors", "details"):
            if not isinstance(target.get(field), str) or not target[field].strip():
                raise ValueError(f"Missing {field} for outfit {key}")


def teacher_gate(author, n):
    check_targets(author, n)
    review = author.get("transfer_review")
    if not isinstance(review, dict) or not isinstance(review.get("evidence"), str) or not review["evidence"].strip():
        raise ValueError("Missing transfer_review with teacher evidence")
    seeds = review.get("seeds")
    if not isinstance(seeds, list) or len(seeds) < 2 or not all(type(s) is int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("transfer_review requires at least two distinct seeds")
    rows = review.get("groups")
    if not isinstance(rows, dict) or set(rows) != {str(i) for i in range(1, n + 1)}:
        raise ValueError("transfer_review must cover every frozen group")
    for number, cases in rows.items():
        if not isinstance(cases, dict) or "default" not in cases or not all(k.strip() for k in cases):
            raise ValueError(f"Missing default teacher probe for group {number}")
        for case, values in cases.items():
            if not isinstance(values, list) or len(values) != len(seeds) or any(v is not True for v in values):
                raise ValueError(f"Teacher failed group {number} case {case}. Stop migration.")
    return ("multi" if n > 1 else "outfit"), True


def resolve_plan(root, epochs=0, dim=0, alpha=0):
    if not (root / "dataset.toml").is_file():
        raise ValueError("Missing dataset.toml")
    frozen = document(root / "groups.json")
    groups = frozen.get("groups")
    if not isinstance(groups, list) or not groups or any(
        not isinstance(g, dict) or g.get("group") != i for i, g in enumerate(groups, 1)
    ):
        raise ValueError("Expected consecutive frozen groups numbered from 1")
    n = len(groups)
    counts = [0] * n
    for image in (root / "dataset").glob("*.png"):
        match = re.match(r"g([0-9]+)_", image.name)
        if not match or not 1 <= int(match[1]) <= n or not image.is_file():
            raise ValueError(f"Invalid frozen image group: {image.name}")
        counts[int(match[1]) - 1] += 1
    images = sum(counts)
    per = counts[0]
    if len(set(counts)) != 1:
        raise ValueError("Unequal image counts in frozen groups")
    if images < 8 or frozen.get("quota_per_group", per) != per or frozen.get("total_images", images) != images:
        raise ValueError("Dataset too small or counts disagree with groups.json")

    path = root / "author-groups.json"
    author = document(path) if path.is_file() else {}
    if n > 1 and "transfer_review" not in author:
        if author.get("base_index") is not None or "outfit_targets" in author:
            check_targets(author, n)
        task, admitted = "multi", False  # Allow historical preview only.
    else:
        task, admitted = teacher_gate(author, n)
    overrides = {k: v for k, v in dict(dim=dim, alpha=alpha, epochs=epochs).items() if v}
    dim = dim or 32
    alpha = alpha or dim // 2
    epochs = epochs or 20
    if not (8 <= dim <= 128 and 4 <= alpha <= 128 and 1 <= epochs <= 40):
        raise ValueError("Expected dim 8..128, alpha 4..128 and epochs 1..40")
    warnings = []
    if not admitted:
        warnings.append("Missing transfer_review. Preview only. Training blocked.")
    extrapolated = (n not in (5, 6) or per != 16 or epochs != 20
                    or (dim, alpha) not in ((32, 16), (48, 24)))
    if extrapolated:
        warnings.append("Outside the 5/6-group benchmark settings. Validate on actual images.")
    if per < 12:
        warnings.append("Small quota. Review coverage before an explicit epoch override.")
    if epochs != 20:
        warnings.append("Different cosine horizon. Not equivalent to an intermediate checkpoint.")
    interval = 4 if epochs >= 16 else 2
    checkpoints = [*range(interval, epochs, interval), epochs]
    return dict(task=task, groups=n, images=images, per_group=per, dim=dim, alpha=alpha,
                epochs=epochs, total_steps=images * epochs, save_every=interval,
                checkpoint_epochs=checkpoints,
                checkpoint_steps=[images * e for e in checkpoints],
                scheduler="cosine", extrapolated=extrapolated, overrides=overrides,
                teacher_admitted=admitted, blocked=not admitted or (per < 12 and "epochs" not in overrides),
                warnings=warnings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--check-teacher", action="store_true", help="Read author.json before freezing")
    for key in ("epochs", "dim", "alpha"):
        parser.add_argument("--" + key, type=int, default=0)
    try:
        args = parser.parse_args()
        if args.check_teacher:
            author = document(args.root)
            groups = author.get("groups")
            task, _ = teacher_gate(author, len(groups) if isinstance(groups, list) else 0)
            print(json.dumps(dict(status="pass", task=task)))
        else:
            print(json.dumps(resolve_plan(args.root, args.epochs, args.dim, args.alpha)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
