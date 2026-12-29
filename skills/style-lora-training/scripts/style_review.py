"""Read human ratings and verify paired style renders against a weight audit."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
        return h.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_image(plan, row, key):
    path = plan.parent / row[key]
    sha = digest(path)
    require(sha == row["sha256" if key == "image" else "reference_sha256"], "image hash mismatch")
    with Image.open(path) as img:
        img.verify()
    return sha


def decide(weight, health, strength, screen, confirm):
    sha = digest(weight)
    audit = load(health)
    require(audit["sha256"] == sha and audit["modules"] > 0 and audit["nan_inf"] == 0, "invalid weight audit")
    require(0 < strength < float("inf"), "expected positive strength")
    signatures, seen_images, seen_seeds = {}, set(), set()
    control_notes = []
    expected = None
    for phase, paths in (("screen", screen), ("confirm", confirm)):
        if not paths:
            if phase == "confirm":
                return dict(action="confirm", eligible=False, weight_sha256=sha, control_notes=control_notes)
            raise ValueError("missing screening data")
        require(len(paths) >= 2, "two independent plans required per phase")
        failures, pending = [], []
        for path in paths:
            pairs = {}
            for row in load(path):
                w, key = row["weight"], row["probe"]
                if w not in (0, strength):
                    continue
                require(row["lora_sha256"] == sha and row["arch"] == audit["arch"], "wrong checkpoint or architecture")
                pair = pairs.setdefault(key, {})
                require(w not in pair, "duplicate probe and weight")
                pair[w] = row
                ref = check_image(path, row, "reference")
                image = check_image(path, row, "image")
                require(image != ref and image not in seen_images, "duplicate output or reference copy")
                seen_images.add(image)
                signature = (ref, row["prompt"], row["negative"], row["checkpoint"],
                             row["steps"], row["cfg"], row["width"], row["height"])
                require(signatures.setdefault((key, w), signature) == signature, "evaluation settings changed")
            require(len(pairs) >= 2, "use at least two distinct probes")
            if expected is None:
                expected = set(pairs)
            require(set(pairs) == expected, "probe coverage changed")
            for key, pair in pairs.items():
                require(set(pair) == {0, strength}, "missing base or candidate")
                row = pair[strength]
                base_prompt = pair[0]["prompt"]
                require(base_prompt.strip() and (row["prompt"] == base_prompt or
                        row["prompt"].endswith(", " + base_prompt)), "base prompt mismatch")
                seed = row["seed"]
                require(type(seed) is int and seed == pair[0]["seed"] and seed not in seen_seeds,
                        "require independent seeds and matched base")
                seen_seeds.add(seed)
                for field in ("negative","checkpoint","steps","cfg","width","height","reference_sha256"):
                    require(row[field] == pair[0][field], "base settings mismatch")
                checks = row.get("checks", {})
                for field in ("style", "control", "pollution", "integrity"):
                    result = checks.get(field)
                    # Old leakage failures mixed harmless variation with real contamination.
                    if field == "pollution" and field not in checks and checks.get("leakage") == "pass":
                        result = "pass"
                    label = f"{phase} {key} seed {seed} {field}"
                    if result == "fail" and field == "control":
                        control_notes.append(label)
                    elif result == "fail":
                        failures.append(label)
                    elif result != "pass":
                        pending.append(label)
        if failures or pending:
            return dict(action="diagnose" if failures else "review", eligible=False,
                        failed=failures, pending=pending, weight_sha256=sha, control_notes=control_notes)
    return dict(action="deliver", eligible=True, strength=strength, weight_sha256=sha, control_notes=control_notes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weight", type=Path)
    p.add_argument("health", type=Path)
    p.add_argument("--strength", type=float, required=True)
    p.add_argument("--screen", nargs="+", type=Path, required=True)
    p.add_argument("--confirm", nargs="+", type=Path)
    try:
        print(json.dumps(decide(**vars(p.parse_args())), indent=2))
    except (ValueError, TypeError, KeyError, OSError, AttributeError) as exc:
        p.error(str(exc))
