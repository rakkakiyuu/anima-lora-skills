"""Offline inventory and explicit user selection. No training or in-place edits."""
import argparse
import csv
import html
import hashlib
import json
import re
from datetime import date
from pathlib import Path

from PIL import Image, ImageOps, ImageDraw

import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from selection import sha as digest
from caption_review import TAGS, template
from visual_triage import Detector, analyze, measure

EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".jfif", ".jpe"}
RISKS = TAGS | {"watermark","sample watermark","signature","username","artist name",
         "text","english text","japanese text","chinese text","subtitle","subtitles",
         "speech bubble","sound effects","comic","4koma","multiple views","cover page",
         "lineart","sketch","unfinished","wip","work in progress","monochrome","greyscale",
         "collaboration","multiple artists","photo","lowres","jpeg artifacts"}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


def metadata(path, rel, meta):
    entry = meta.get(rel,{})
    match = re.search(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)",rel)
    when = entry.get("date",match[1] if match else "")
    if when:
        when = date.fromisoformat(when).isoformat()
    default = str(Path(rel).parent) if match and match[1] in str(Path(rel).parent) else rel
    work = entry.get("work") or default
    cap = path.with_suffix(".txt")
    tags = set()
    if cap.is_file() and not cap.is_symlink():
        tags = {v.strip().lower().replace("_"," ") for v in cap.read_text(encoding="utf-8-sig").split(",")}
    return when,work,sorted(tags & RISKS)


def scan(args):
    root = args.source.resolve(strict=True)
    check(root.is_dir(), "expected image directory")
    out = args.out.resolve()
    check(not out.is_relative_to(root), "keep inventory outside source")
    meta = read(args.metadata) if args.metadata else {}
    check(isinstance(meta,dict) and all(isinstance(row,dict) for row in meta.values()), "expected metadata object")
    check(not out.exists(),"use a fresh inventory directory")
    detector = Detector(args.text_model) if args.text_model else None
    items, errors = [], []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in EXT or not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        check(path.resolve().is_relative_to(root), "source link outside dataset")
        when,work,tags = metadata(path,rel,meta)
        try:
            with Image.open(path) as raw:
                img = ImageOps.exif_transpose(raw).convert("RGB")
                check(min(img.size)>=8,"image too small")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            errors.append(dict(path=rel, reason=str(exc)))
            continue
        flags,panels,fp,features = measure(img)
        boxes = detector(img) if detector else []
        if boxes:
            flags.append("text_regions")
            if any(b[1]>.7*img.height and b[2]-b[0]>.3*img.width for b in boxes):
                flags.append("possible_subtitles")
        if min(img.size)<512:
            flags.append("small")
        bpp = path.stat().st_size*8/(img.width*img.height)
        if bpp<.45:
            flags.append("compressed")
        cap = path.with_suffix(".txt")
        check(not cap.is_symlink(), "caption link not supported")
        items.append(dict(pixel_hash=hashlib.sha256(img.tobytes()).hexdigest(), path=rel, sha256=digest(path), caption_sha256=digest(cap) if cap.is_file() else None,
                          date=when,work=work,creator=meta.get(rel,{}).get("creator",""),
                          flags=flags+tags, size=list(img.size), pixels=img.width*img.height,
                          text_boxes=boxes, panels=panels, dhash=fp, features=features))
        if len(items)%50==0:
            print("Scanned",len(items),flush=True)
    check(items,"no readable images")
    check(set(meta) <= {r["path"] for r in items+errors}, "metadata points to absent images")
    creators={r["creator"] for r in items if r["creator"]}
    if len(creators)>1:
        for row in items:
            row["flags"].append("mixed_creator_credits")
    families(items)
    reps,changes = analyze(items)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"inventory.json",dict(source=str(root), text_model_sha256=digest(args.text_model) if detector else None,
          items=items,errors=errors,changes=changes,
          features=["brightness","contrast","dark_share","chroma","chroma_spread","edge","strong_edge","paper"]))
    with (out/"review.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id","action","reason","boxes","date","group","family","flags","sha256","distinct"])
        for i,r in enumerate(items):
            writer.writerow([i,"pending","","",r["date"],r["group"],r["family"]," ".join(r["flags"]),r["sha256"],""])
    gallery(out,root,items,changes,bool(detector))
    print(json.dumps(dict(images=len(items),works=len(reps),unreadable=len(errors),
                          dated=sum(bool(r["date"]) for r in reps),changes=len(changes),
                          text_scan=bool(detector),decision="await_user_scope")))


def families(items):
    parent = list(range(len(items)))

    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i

    works,hashes = {},{}
    for i,r in enumerate(items):
        for index,key in ((works,r["work"]),(hashes,(tuple(r["size"]),r["pixel_hash"]))):
            if key in index:
                parent[find(i)] = find(index[key])
                if index is hashes:
                    r["flags"].append("duplicate")
            index[key]=i
        for j in range(i):
            other=items[j]
            if other["work"]==r["work"]:
                continue
            dist=(int(other["dhash"],16)^int(r["dhash"],16)).bit_count()
            if dist<=8:
                r["flags"].append("possible_variant")
                r["near_id"]=j
                break
    for i,r in enumerate(items):
        r["family"]=find(i)


def gallery(out,root,items,changes,detected):
    blocks = ['<!doctype html><meta charset="utf-8"><title>Review</title>',
              '<style>body{background:#181818;color:white;font:16px sans-serif}figure{display:inline-block;vertical-align:top;width:270px;margin:8px}a{display:block;position:relative}img{width:100%;display:block}i{position:absolute;outline:2px solid}input:not(:checked)~section i{display:none}</style>',
              '<h1>Visual review</h1>Possible changes (not automatic cutoffs)']
    for c in changes:
        blocks.append(f'<p>{c["before"]} → {c["after"]} · {c["score"]}</p>')
    if not detected:
        blocks.append("<p>Text detector not run. Review originals.</p>")
    blocks.append('<input type="checkbox" id="overlay"><label for="overlay">Show text candidates (red) and panel proposals (cyan)</label><section>')
    for title,order in [("Timeline",sorted(range(len(items)),key=lambda i:items[i]["date"] or "9999")),
                        ("Appearance groups",sorted(range(len(items)),key=lambda i:items[i]["group"])),
                        ("All files",range(len(items)))]:
        blocks.append(f"<h2>{title}</h2>")
        for i in order:
            r=items[i]
            if title!="All files" and not r.get("representative"):
                continue
            path=root/r["path"]
            url=html.escape(path.as_uri(),quote=True)
            flags=html.escape(" ".join(r["flags"]))
            w,h=r["size"]
            blocks.append(f'<figure id="row-{title[:2]}-{i}"><a href="{url}"><img loading="lazy" style="aspect-ratio:{w}/{h}" src="{url}">')
            for color,boxes in [("red",r["text_boxes"]),("cyan",r["panels"])]:
                for x,y,right,bottom in boxes:
                    blocks.append(f'<i style="color:{color};left:{100*x/w}%;top:{100*y/h}%;width:{100*(right-x)/w}%;height:{100*(bottom-y)/h}%"></i>')
            creator=html.escape(str(r["creator"]))
            blocks.append(f'</a><figcaption>#{i} {r["date"] or "undated"} · G{r["group"]} · family {r["family"]} · {creator} {flags}</figcaption></figure>')
    (out/"review.html").write_text("\n".join(blocks+["</section>"]),encoding="utf8")


def rects(raw,size):
    boxes = json.loads(raw)
    check(isinstance(boxes,list) and boxes, "specify reviewed rectangles")
    for box in boxes:
        check(isinstance(box,list) and len(box)==4 and all(type(i)==int for i in box),
              "expected integer [left,top,right,bottom]")
        x,y,w,h = box
        check(0<=x<w<=size[0] and 0<=y<h<=size[1],"rectangle out of bounds")
    return boxes


def select(args):
    audit = args.audit
    doc = read(audit/"inventory.json")
    root = Path(doc["source"]).resolve(strict=True)
    out = args.out.resolve()
    check(not out.is_relative_to(root) and not out.exists(),"choose a new output outside source")
    start,end = args.confirmed_range or ["0001-01-01","9999-12-31"]
    start,end = [date.fromisoformat(v).isoformat() for v in (start,end)]
    check(start<=end,"reversed range")
    with (audit/"review.csv").open(encoding="utf-8-sig",newline="") as stream:
        rows = list(csv.DictReader(stream))
    check(len(rows)==len(doc["items"]) and len({r["id"] for r in rows})==len(rows),"incomplete review")
    picked, families_seen, held = [], set(), set()
    for i,r in enumerate(sorted(rows,key=lambda a:int(a["id"]))):
        item=doc["items"][i]
        check(r["id"]==str(i) and r["date"]==item["date"] and r["family"]==str(item["family"])
              and r["sha256"]==item["sha256"],"stale review")
        action=r["action"]
        eligible=args.confirmed_all or start<=item["date"]<=end
        if not eligible:
            check(action in ("pending","exclude"),"selection outside confirmed period")
            continue
        check(action in ("keep","crop","mask","exclude","holdout") and r["reason"].strip(),
              f"review required: #{i}")
        if action=="exclude":
            continue
        hold = action=="holdout"
        if item["family"] in families_seen:
            related = [(prev,other) for prev,_,_,other,_ in picked if other["family"]==item["family"]]
            check(all((prev["action"]=="holdout")==hold and prev.get("distinct")=="yes"
                      and r.get("distinct")=="yes" and other["sha256"]!=item["sha256"]
                      for prev,other in related),
                  "one representative per work unless distinct variants share the same split")
        families_seen.add(item["family"])
        if hold:
            held.add(item["family"])
        src=(root/item["path"]).resolve(strict=True)
        check(src.is_relative_to(root) and digest(src)==item["sha256"],"source changed")
        boxes=rects(r["boxes"],item["size"]) if action in ("crop","mask") else []
        check(boxes or not r["boxes"].strip(),"unexpected rectangles")
        for prev,_,_,other,_ in picked:
            if (prev["action"]=="holdout")!=hold:
                check((int(other["dhash"],16)^int(item["dhash"],16)).bit_count()>4 or
                      r.get("distinct","")=="yes" and prev.get("distinct","")=="yes",
                      "near-match crosses holdout: review both works and mark distinct only if unrelated")
        picked.append((r,src,boxes,item,i))
    check(held and len(families_seen)>len(held),"require separate training and holdout works")
    for role in ("train","holdout"):
        (out/role).mkdir(parents=True,exist_ok=False)
    records=[]
    exported=set()
    for r,src,boxes,item,i in picked:
        action=r["action"]
        with Image.open(src) as im:
            im=ImageOps.exif_transpose(im).convert("RGB")
            if action=="mask":
                im=im.convert("RGBA")
                for x,y,w,h in boxes:
                    ImageDraw.Draw(im).rectangle((x,y,w-1,h-1),fill=(0,0,0,0))
                check(im.getchannel("A").getbbox(),"empty mask")
            for j,box in enumerate(boxes if action=="crop" else [None]):
                role="holdout" if action=="holdout" else "train"
                target=out/role/f"{i:06d}_{j:02d}.png"
                sample = im.crop(box) if box else im
                pixels = (sample.size, hashlib.sha256(sample.convert("RGB").tobytes()).digest())
                check(pixels not in exported, f"duplicate output pixels at #{i}")
                exported.add(pixels)
                sample.save(target)
                cap=src.with_suffix(".txt")
                if action=="keep" and item["caption_sha256"]:
                    check(cap.resolve().is_relative_to(root) and digest(cap)==item["caption_sha256"],"caption changed")
                    target.with_suffix(".txt").write_bytes(cap.read_bytes())
                records.append(dict(file=target.relative_to(out).as_posix(), sha256=digest(target),
                                    source_sha256=item["sha256"], date=item["date"], family=item["family"],
                                    work=item["work"], action=action, boxes=[box] if box else boxes, reason=r["reason"]))
    template(out,records)
    write(out/"selection.json",dict(scope=args.confirmed_range or "all", inventory=digest(audit/"inventory.json"),
                                   review=digest(audit/"review.csv"),files=records))
    print("Selected",len(records),"images. Inspect derived images and caption them independently before freeze.")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("scan")
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--metadata",type=Path)
    p.add_argument("--text-model",type=Path)
    p=sub.add_parser("select")
    p.add_argument("audit",type=Path)
    p.add_argument("out",type=Path)
    scope=p.add_mutually_exclusive_group(required=True)
    scope.add_argument("--confirmed-range",nargs=2,metavar=("START","END"))
    scope.add_argument("--confirmed-all",action="store_true")
    try:
        args=parser.parse_args()
        (scan if args.command=="scan" else select)(args)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.error(str(exc))
