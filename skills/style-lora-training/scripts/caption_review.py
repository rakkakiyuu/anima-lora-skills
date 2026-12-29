"""Resolve reviewed WD14 censor tags without editing source captions or pixels."""
import csv
from pathlib import Path

CHOICES = {
    "none": (),
    "generic": ("censored",),
    "mosaic": ("censored", "mosaic censoring"),
    "bar": ("censored", "bar censor"),
    "both": ("censored", "bar censor", "mosaic censoring"),
}
TAGS = frozenset(CHOICES["both"])


def canonical(tag):
    return " ".join(tag.lower().replace("_", " ").split())


def template(root, records):
    with (root / "censor_review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "sha256", "decision"])
        for r in records:
            if r["file"].startswith("train/"):
                writer.writerow([r["file"], r["sha256"], ""])


def decisions(src, records):
    expected = {r["file"]: r["sha256"] for r in records if r["file"].startswith("train/")}
    review = src.parent / "censor_review.csv"
    with review.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(expected) or {r["file"]: r["sha256"] for r in rows} != expected:
        raise ValueError("Stale or incomplete censor_review.csv")
    chosen = {}
    for r in rows:
        choice = r["decision"].strip().lower()
        cap = (src.parent / r["file"]).with_suffix(".txt")
        tags = {canonical(t) for t in cap.read_text(encoding="utf-8-sig").split(",")}
        if not choice and not tags & TAGS:
            continue
        if choice not in CHOICES:
            raise ValueError(f"Review {cap.stem} in censor_review.csv before freezing")
        chosen[cap.name] = choice
    return chosen


def resolve(tags, choice):
    if not choice:
        return tags
    if canonical(tags[0]) in TAGS | {"uncensored"}:
        raise ValueError("Put the style trigger first, before censor tags")
    remove = TAGS if choice == "none" else TAGS | {"uncensored"}
    return [t for t in tags if canonical(t) not in remove] + list(CHOICES[choice])
