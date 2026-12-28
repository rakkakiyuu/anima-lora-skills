"""Validate a single checkpoint against screened and independent human reviews."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_review import audit, require
from training_plan import document, teacher_gate


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def checkpoint(weight, mode):
    with weight.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        require(0 < size <= 100_000_000, "invalid header size")
        meta = json.loads(stream.read(size))["__metadata__"]
    epoch = int(meta["ss_epoch"])
    require(0 < epoch <= mode["epochs"] and meta["ss_lr_scheduler"] == "cosine"
            and int(meta["ss_steps"]) == mode["images"] * epoch
            and int(meta["ss_max_train_steps"]) == mode["images"] * mode["epochs"],
            "weight does not match planned cosine schedule")
    require(int(meta["ss_network_dim"]) == mode["dim"] and
            float(meta["ss_network_alpha"]) == mode["alpha"], "rank or alpha mismatch")
    return epoch


def evaluate(path, groups, sha, excluded, images, expected=None):
    data = document(path)
    cases = data["required"]
    require(set(cases) == {str(i) for i in range(1, groups + 1)}, "cover all groups")
    require(expected is None or cases == expected, "confirmation must repeat the same checks")
    require(len(data["candidates"]) == 1, "one checkpoint per review")
    require(set(data["seeds"]).isdisjoint(excluded), "use independent seeds")
    require(any("ood" in row for row in cases.values()), "missing ood case")
    core = {"identity", "structure", "colors", "details", "integrity"}
    for row in cases.values():
        require("default" in row and set(row) <= {"default", "ood"} and all(core <= set(keys) for keys in row.values()),
                "missing default or mandatory checks")
    result = next(iter(audit(data, path.parent)["results"].values()))
    require(not result["pending"], f"incomplete evidence: {result['pending']}")
    for row in next(iter(data["candidates"].values())):
        image = path.parent / row["image"]
        record = document(image.with_suffix(".json"))
        label = f"g{int(row['group']):02d}_s"
        if row["case"] == "ood":
            label = "ood_" + label
        require(record["name"].startswith(label), "wrong group or case in render record")
        loaders = [node["inputs"] for node in record["graph"].values()
                   if "strength_model" in node.get("inputs", {})]
        require(len(loaders) == 1 and loaders[0]["strength_model"] == 0.8
                and loaders[0].get("strength_clip") == 0.8, "expected one migration LoRA at 0.8")
        key = digest(image)
        require(key not in images and record["sha256"] == key and record["lora_sha256"] == sha
                and record["seed"] == row["seed"], "duplicate image or render provenance mismatch")
        images.add(key)
    excluded.update(data["seeds"])
    return cases, result["failed"]


def decide(run, weight, screen, confirm):
    mode = document(run / "training-mode.json")
    plan = mode.get("plan", mode)
    require(plan["teacher_admitted"] is True and plan["blocked"] is False, "training plan blocked")
    author = document(run / "author-groups.json")
    teacher_gate(author, mode["groups"])
    epoch = checkpoint(weight, mode)
    sha = digest(weight)
    weights = json.loads((run / "weights.json").read_text(encoding="utf-8-sig"))
    require(any(item["file"] == weight.name and item["sha256"] == sha and item["finite"] is True
                for item in weights), "run weights.py for this checkpoint")
    seeds = set(author["transfer_review"]["seeds"])
    images = set()
    cases, failed = evaluate(screen, mode["groups"], sha, seeds, images)
    action = "confirm"
    if confirm:
        require(not failed, "screen failed")
        _, failed = evaluate(confirm, mode["groups"], sha, seeds, images, cases)
        action = "deliver"
    if failed:
        action = "review_next" if not confirm and epoch < mode["epochs"] else "diagnose"
    return dict(action=action, epoch=epoch, horizon=mode["epochs"], failed=failed,
                eligible=action == "deliver", weight_sha256=sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "weight", "screen"):
        parser.add_argument(name, type=Path)
    parser.add_argument("confirm", type=Path, nargs="?")
    parser.add_argument("--signal", action="store_true", help="Apply decision to the matching paused trainer")
    try:
        args = parser.parse_args()
        decision = decide(args.run, args.weight, args.screen, args.confirm)
        if args.signal and decision["action"] != "confirm":
            from review_pause import signal
            signal(args.run, decision)
        print(json.dumps(decision, indent=2))
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        parser.error(str(exc))
