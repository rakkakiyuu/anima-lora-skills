"""Single-process checkpoint rendezvous. The optimizer stays in memory."""
import argparse
import inspect
import json
import os
from pathlib import Path
import time
import uuid


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def publish(path, value):
    tmp = path.with_name(uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def status(run):
    req = read(run / "review-request.json")
    answer = run / "review-answer.json"
    if answer.exists():
        data = read(answer)
        if all(data.get(k) == req[k] for k in ("ticket", "weight_sha256", "epoch")):
            return dict(req, action=data["action"])
    return dict(req, action="waiting")


def signal(run, result):
    req = status(run)
    if req["action"] != "waiting" or any(req[k] != result[k] for k in ("epoch", "weight_sha256")):
        raise ValueError("No matching pending checkpoint")
    if result["action"] not in ("review_next", "deliver", "diagnose", "stop"):
        raise ValueError("Independent confirmation still required")
    publish(run / "review-answer.json", dict(req, action=result["action"]))


def wait(run, weight, epoch, interval=2):
    from checkpoint_review import digest
    req = dict(ticket=uuid.uuid4().hex, epoch=epoch, weight=weight.name, weight_sha256=digest(weight))
    publish(run / "review-request.json", req)
    print("Review pending", req, flush=True)
    while True:
        response = status(run)
        if response["ticket"] != req["ticket"]:
            raise RuntimeError("Review request superseded")
        if response["action"] == "review_next":
            return
        if response["action"] in ("deliver", "diagnose", "stop"):
            print("Stopped at checkpoint:", response["action"], weight, flush=True)
            raise SystemExit(0)
        time.sleep(interval)


def install(trainer):
    original = trainer._save_model
    if not {"args","epoch_no","ckpt_name","accelerator"} <= set(inspect.signature(original).parameters):
        raise RuntimeError("Unsupported sd-scripts checkpoint API")

    def save(self, **kwargs):
        args = kwargs["args"]
        result = original(self, **kwargs)
        if kwargs["epoch_no"] < args.max_train_epochs:
            if kwargs["accelerator"].num_processes != 1:
                raise RuntimeError("Review pause requires one process")
            weight = Path(args.output_dir) / kwargs["ckpt_name"]
            wait(weight.parent.parent, weight, kwargs["epoch_no"])
        return result

    trainer._save_model = save


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--stop", action="store_true")
    args = parser.parse_args()
    try:
        if args.stop:
            signal(args.run, dict(status(args.run), action="stop"))
        print(json.dumps(status(args.run)))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
