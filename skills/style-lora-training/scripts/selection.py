"""Bind selected works to frozen images, captions and the actual training configuration."""
import hashlib
import json
import sys
from pathlib import Path

EXT = {".png",".jpg",".jpeg",".webp",".bmp",".jfif",".jpe",".avif",".gif",".tif",".tiff"}


def sha(p):
    with p.open("rb") as stream:
        h=hashlib.sha256()
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            h.update(chunk)
        return h.hexdigest()


def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def require(ok,message):
    if not ok:
        raise ValueError(message)


def check_selection(src,alpha):
    manifest=src.parent/"selection.json"
    require(src.name=="train" and manifest.is_file(), "Run curate.py scan and select after user scope confirmation")
    doc=load(manifest)
    required={r["file"]:r["sha256"] for r in doc["files"]}
    require(doc["scope"] and len(required)==len(doc["files"]), "Invalid scope or duplicate entry")
    train={r["family"] for r in doc["files"] if r["file"].startswith("train/")}
    held={r["family"] for r in doc["files"] if r["file"].startswith("holdout/")}
    require(train and held and not train & held,"Training and holdout families overlap or are missing")
    require(alpha or not any(r["action"]=="mask" for r in doc["files"]), "Masked data needs --alpha-mask")
    for role in ("train","holdout"):
        folder=src.parent/role
        observed={role+"/"+p.name:sha(p) for p in folder.iterdir() if p.suffix.lower() in EXT}
        require(observed=={p:v for p,v in required.items() if p.startswith(role+"/")},"Selection changed: "+role)
    for img in src.glob("*.png"):
        cap=img.with_suffix(".txt")
        require(cap.is_file() and cap.read_text(encoding="utf-8-sig").strip(),"Missing caption: "+img.name)
    return sha(manifest)


def snapshot(run,meta):
    files={str(p):sha(p) for p in Path(meta["source_dataset"]).glob("*.txt")}
    for subset in meta["subsets"]:
        folder=Path(subset["image_dir"])
        for p in folder.iterdir():
            if p.suffix.lower() in EXT or p.suffix.lower()==".txt":
                files[str(p)]=sha(p)
    return dict(files=files,censor_review=sha(Path(meta["source_dataset"]).parent/"censor_review.csv"),
                config=sha(run/"dataset.toml"),metadata=sha(run/"dataset_meta.json"))


def verify(run,arch=None):
    stamp=run/"selection-lock.json"
    require(stamp.is_file(),"Missing reviewed dataset lock. Re-freeze after user scope confirmation.")
    meta=load(run/"dataset_meta.json")
    require(arch is None or meta["arch"]==arch,"Architecture changed")
    require(check_selection(Path(meta["source_dataset"]),meta["alpha_mask"])==meta["selection_sha256"],
            "Selection changed")
    require(snapshot(run,meta)==load(stamp),"Frozen dataset or configuration changed")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
    print("Selection verified")
