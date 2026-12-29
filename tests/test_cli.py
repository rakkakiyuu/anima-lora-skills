"""Offline CLI contracts. No model, network, trainer or GPU required."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "skills/lora-cross-model-migration/scripts"
S = ROOT / "skills/style-lora-training/scripts"


TARGET = {"source":"author_reference","reference":"design.png","structure":"long coat",
          "colors":"navy","details":"silver buttons"}


class Contracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)

    def cli(self, *args, fails=False):
        r = subprocess.run([sys.executable, "-B", *map(str, args)], cwd=self.d,
                           capture_output=True, text=True, timeout=20)
        self.assertEqual(r.returncode != 0, fails, r.stderr)
        return r.stderr if fails else r.stdout

    def test_base_only(self):
        (self.d / "cand").mkdir()
        Image.new("RGB", (10, 20)).save(self.d / "cand/look.png")
        meta = dict(groups=1, outfit_groups=[], seeds=[1], base_rows=["look"])
        (self.d / "eval_meta.json").write_text(json.dumps(meta))
        self.cli(M / "eval_simple.py", "sheet", self.d)
        self.assertTrue((self.d / "base_unseen_check.jpg").exists())

    def test_sheet(self):
        for i in range(7):
            Image.new("RGB", (12, 12)).save(self.d / f"g01_{i}.png")
        out = self.d / "sheet.jpg"
        self.cli(M / "sheet.py", self.d, out)
        with Image.open(out) as image:
            self.assertLessEqual(max(image.size), 1200)
        self.assertLessEqual(out.stat().st_size, 400000)


    def test_recipes(self):
        cmd = [M / "train.py", "--plan-only", self.d]
        (self.d / "dataset.toml").touch()
        images = self.d / "dataset"
        images.mkdir()
        for g in range(1,12):
            for k in range(16):
                (images / f"g{g:02}_{k}.png").touch()
        (self.d / "groups.json").write_text(json.dumps({"groups": [{"group":i+1} for i in range(11)]}))
        plan = json.loads(self.cli(*cmd))
        self.assertEqual([plan[k] for k in ("dim", "alpha", "epochs", "total_steps")], [32, 16, 20, 3520])
        self.assertNotIn("candidates",plan)
        self.assertTrue(plan["blocked"])
        self.assertIn("transfer_review",self.cli(M / "train.py",self.d,"--epochs","20",fails=True))
        self.cli(*cmd,"--profile","experimental",fails=True)
        manual = json.loads(self.cli(*cmd,"--epochs","12","--dim","64"))
        self.assertEqual((manual["epochs"],manual["alpha"]), (12,32))
        (images / "g01_extra.png").touch()
        self.assertIn("Unequal",self.cli(*cmd,fails=True))
        self.assertFalse((self.d / "weights").exists())

    def single(self, base=None, **changes):
        (self.d / "groups.json").write_text('{"groups":[{"group":1}]}')
        review = dict(seeds=[11,12], evidence="teacher comparison sheet",
                      groups={"1":{"default":[True,True],"coat":[True,True],"uniform":[True,True]}})
        review["groups"]["1"].update(changes)
        data = dict(base_index=base, groups=[dict(index=1)], outfit_targets={"1":TARGET}, transfer_review=review)
        (self.d / "author-groups.json").write_text(json.dumps(data))

    def test_single_scope(self):
        (self.d / "dataset.toml").touch()
        (self.d / "dataset").mkdir()
        for i in range(24):
            (self.d / "dataset" / f"g01_{i}.png").touch()
        cmd = [M / "train.py", self.d, "--plan-only"]
        self.single()
        self.assertEqual(json.loads(self.cli(*cmd))["epochs"],20)
        self.single(coat=[True,False])
        self.assertIn("coat",self.cli(*cmd,"--epochs","20",fails=True))
        self.single(1)
        self.assertIn("base_index",self.cli(*cmd,fails=True))
        self.single(default=[False,True])
        self.assertIn("default",self.cli(*cmd,fails=True))
        self.single()
        path = self.d / "author-groups.json"
        author = json.loads(path.read_text())
        author.pop("outfit_targets")
        path.write_text(json.dumps(author))
        self.assertIn("outfit_targets", self.cli(*cmd,fails=True))
        for source in ("generated", "guessed"):
            author["outfit_targets"]={"1":dict(TARGET,source=source)}
            path.write_text(json.dumps(author))
            self.assertIn("source",self.cli(*cmd,fails=True))

    def test_checkpoint_decision(self):
        self.single()
        meta = dict(ss_epoch="8",ss_steps="128",ss_max_train_steps="320",ss_lr_scheduler="cosine",
                    ss_network_dim="32",ss_network_alpha="16.0")
        weight = self.d / "model.safetensors"
        def save():
            header=json.dumps({"__metadata__":meta}).encode()
            weight.write_bytes(len(header).to_bytes(8,"little")+header)
        save()
        (self.d / "training-mode.json").write_text(json.dumps(dict(
            groups=1, images=16, dim=32,alpha=16,epochs=20,teacher_admitted=True,blocked=False)))
        def report(name,seeds):
            f=self.d / (name+".json")
            checks=dict(identity="pass",structure="pass",colors="pass",details="pass",integrity="pass")
            rows=[]
            for case in ("default","ood"):
                for seed in seeds:
                    label = "ood_g01" if case=="ood" else "g01"
                    img=self.d / f"{label}_s{seed}.png"
                    Image.new("RGB",(5,5),(seed,len(rows),2)).save(img)
                    img.with_suffix(".json").write_text(json.dumps(dict(seed=seed,name=img.stem,
                        graph={"1":{"inputs":{"strength_model":0.8,"strength_clip":0.8}}},
                        sha256=hashlib.sha256(img.read_bytes()).hexdigest(),
                        lora_sha256=hashlib.sha256(weight.read_bytes()).hexdigest())))
                    rows.append(dict(group="1",case=case,seed=seed,image=img.name,checks=checks))
            f.write_text(json.dumps(dict(required={"1":{k:list(checks) for k in ("default","ood")}},
                                         seeds=seeds,candidates={"model":rows})))
            return f
        screen=report("screen",[21,22])
        confirm=report("confirm",[31,32])
        cmd=[M/"checkpoint_review.py",self.d,weight,screen]
        self.assertIn("weights.json",self.cli(*cmd,fails=True))
        (self.d/"weights.json").write_text(json.dumps([dict(file=weight.name,finite=True,
            sha256=hashlib.sha256(weight.read_bytes()).hexdigest())]))
        self.assertEqual(json.loads(self.cli(*cmd))["action"],"confirm")
        self.assertIn("independent",self.cli(*cmd,screen,fails=True))
        self.assertEqual(json.loads(self.cli(*cmd,confirm))["action"],"deliver")
        original=confirm.read_text()
        bad=json.loads(original)
        bad["candidates"]["model"][0]["checks"]["structure"]="fail"
        confirm.write_text(json.dumps(bad))
        self.assertEqual(json.loads(self.cli(*cmd,confirm))["action"],"diagnose")
        bad["candidates"]["model"].pop()
        confirm.write_text(json.dumps(bad))
        self.assertIn("incomplete",self.cli(*cmd,confirm,fails=True))
        confirm.write_text(original)
        data=json.loads(screen.read_text())
        data["candidates"]["model"][0]["checks"]["details"]="fail"
        screen.write_text(json.dumps(data))
        self.assertEqual(json.loads(self.cli(*cmd))["action"],"review_next")
        meta["ss_max_train_steps"]="128"
        save()
        self.assertIn("schedule",self.cli(*cmd,fails=True))

    def test_short_run(self):
        (self.d / "dataset.toml").touch()
        (self.d / "dataset").mkdir()
        self.single()
        for i in range(8):
            (self.d / "dataset" / f"g01_{i}.png").touch()
        plan = json.loads(self.cli(M / "train.py", self.d, "--plan-only"))
        self.assertEqual(plan["total_steps"], 160)
        self.assertTrue(plan["warnings"])
        self.assertIn("quota", self.cli(M / "train.py", self.d, fails=True))
        self.assertFalse((self.d / "weights").exists())

    def test_style_training_plans(self):
        cfg = self.d / "config.json"
        cfg.write_text(json.dumps({k:str(self.d) for k in
            ("models_dir","sd_scripts_dir","python_anima","python_sdxl")}))
        (self.d/"dataset.toml").write_text("shuffle_caption = false")
        args = [S/"train.py", self.d, "--name", "demo", "--config", cfg, "--arch"]
        for arch, mode, dim, alpha in (("anima","dit_only","64","64"),("sdxl","unet_te","32","16")):
            self.assertIn("prepare-only", self.cli(*args,arch))
            meta = json.loads((self.d/"run_meta.json").read_text())
            self.assertEqual(meta["mode"],mode)
            cmd = meta["command"]
            for flag, expected in (("--network_dim",dim),("--network_alpha",alpha),("--save_every_n_epochs","2")):
                self.assertEqual(cmd[cmd.index(flag)+1],expected)
            self.assertEqual("train_llm_adapter=true" in cmd, arch=="anima")
        self.assertIn("mode",self.cli(*args,"anima","--mode","unet_only",fails=True))
        self.assertIn("mode",self.cli(*args,"sdxl","--mode","dit_only",fails=True))
        self.assertIn("optimizer",self.cli(*args,"sdxl","--optimizer","prodigy",fails=True))

    def test_style_weight_audit(self):
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("Install torch and safetensors for style weight checks")
        weight=self.d/"style.safetensors"
        report=self.d/"audit.json"
        cmd=[S/"weights.py",weight,"--json-out",report]
        for prefix, arch in [("lora_unet_down_blocks_1_transformer_blocks_0","sdxl"),
                             ("lora_unet_blocks_20_mlp","anima")]:
            tensors={prefix+".lora_down.weight":torch.eye(2),prefix+".lora_up.weight":torch.eye(2)}
            save_file(tensors,str(weight))
            self.cli(*cmd)
            self.assertEqual(json.loads(report.read_text())["arch"],arch)
        tensors[prefix+".alpha"]=torch.tensor(float("nan"))
        save_file(tensors,str(weight))
        self.assertEqual(self.cli(*cmd,fails=True),"")
        self.assertEqual(json.loads(report.read_text())["nan_inf"],1)

    def test_checkpoint_hook(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        sys.path.insert(0, str(M))
        import review_pause as pause

        class Trainer:
            def _save_model(self, *, args, accelerator, ckpt_name, epoch_no):
                (args.output_dir / ckpt_name).write_bytes(str(epoch_no).encode())

        pause.install(Trainer)
        folder = self.d / "weights"
        folder.mkdir()
        def save(epoch):
            Trainer()._save_model(args=SimpleNamespace(output_dir=folder, max_train_epochs=20),
                                  accelerator=SimpleNamespace(num_processes=1),
                                  ckpt_name=f"{epoch}.bin", epoch_no=epoch)

        def respond(_):
            req = pause.status(self.d)
            self.assertTrue((folder / req["weight"]).is_file())
            action = "review_next" if req["epoch"] == 4 else "deliver"
            pause.signal(self.d, dict(req, action=action))

        with patch.object(pause.time, "sleep", respond):
            save(4)
            with self.assertRaises(SystemExit) as stopped:
                save(8)
            self.assertEqual(stopped.exception.code, 0)
            save(20)
        self.assertEqual(pause.status(self.d)["epoch"], 8)

    def test_pause_gate(self):
        cmd = [M/"review_pause.py",self.d]
        self.cli(*cmd,"--action","review_next",fails=True)
        req = {"epoch":4,"weight_sha256":"a"*64,"ticket":"once"}
        (self.d/"review-request.json").write_text(json.dumps(req))
        self.assertIn("waiting",self.cli(*cmd))
        self.cli(*cmd,"--stop")
        self.assertIn("stop",self.cli(*cmd))
        (self.d/"review-request.json").write_text(json.dumps(dict(req,ticket="next")))
        self.assertIn("waiting",self.cli(*cmd))

    def test_style_selection(self):
        raw, audit, dst = [self.d/n for n in ("raw", "audit", "chosen")]
        raw.mkdir()
        for i in range(8):
            im = Image.new("RGB", (320, 240), (200, 60, i) if i < 4 else (240, 240, 240))
            for x in range(20+i*7, 280, 60):
                im.paste((i, 10, 0), (x, 20, x+8, 220))
            im.save(raw / f"202{i}-03-12_work.png")
        (raw/"2026-03-12_work.txt").write_text("sketch, watermark, comic")
        (raw/"bad.png").write_bytes(b"bad")
        cli = S/"curate.py"
        self.cli(cli, "scan", raw, audit)
        report = json.loads((audit/"inventory.json").read_text())
        self.assertEqual(len(report["errors"]), 1)
        self.assertTrue(report["changes"])
        self.assertIn("watermark",report["items"][6]["flags"])
        cmd = [cli,"select",audit,dst]
        self.cli(*cmd, fails=True)
        cmd += ["--confirmed-range","2026-01-01","2027-12-31"]
        self.cli(*cmd, fails=True)
        import csv
        f = audit/"review.csv"
        with f.open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        for r in rows:
            r.update(action="exclude",reason="other period")
        rows[6].update(action="crop",boxes="[[0,0,140,200],[160,0,320,200]]",reason="clean panels")
        rows[7].update(action="holdout",reason="independent")
        def save():
            with f.open("w",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        save()
        self.cli(*cmd)
        self.assertEqual(len(list((dst/"train").glob("*.png"))),2)
        self.assertFalse(list((dst/"train").glob("*.txt")))
        self.assertEqual(len(list((dst/"holdout").glob("*.png"))),1)
        rows[0].update(action="keep")
        save()
        self.cli(cli,"select",audit,self.d/"out2","--confirmed-range","2026-01-01","2027-12-31",fails=True)
        (raw/"2026-03-12_work.png").write_bytes(b"changed")
        self.cli(cli,"select",audit,self.d/"out3","--confirmed-all",fails=True)


    def test_close_variants(self):
        src = self.d / "editions"
        src.mkdir()
        a = Image.new("RGB", (96, 96), "gray")
        a.save(src / "a.png")
        a.save(src / "copy.png")
        a.paste((128, 0, 0), (3, 8, 10, 12))
        a.save(src / "b.png")
        dst = self.d / "review"
        self.cli(S/"prepare_raw.py", "--source", f"pool={src}", "--out", dst, "--min-short", 64)
        self.assertEqual(len(list(dst.glob("*.png"))), 2)

    def test_style_scope_freeze(self):
        import csv
        raw, audit, chosen, run = [self.d/n for n in ("raw", "audit", "chosen", "run")]
        raw.mkdir()
        for i in range(17):
            Image.new("RGB",(64,64),(i,10,10)).save(raw/f"{i:02}.png")
            (raw/f"{i:02}.txt").write_text("sample")
        cmd = [S/"freeze_dataset.py",chosen/"train","--out",run,"--arch","anima","--no-shuffle"]
        self.cli(cmd[0],raw,*cmd[2:],fails=True)
        meta = self.d/"works.json"
        meta.write_text(json.dumps({"01.png":{"work":"pair"}, "02.png":{"work":"pair"}}))
        self.cli(S/"curate.py","scan",raw,audit,"--metadata",meta)
        f=audit/"review.csv"
        with f.open(encoding="utf-8-sig") as stream:
            rows=list(csv.DictReader(stream))
        for row in rows:
            row.update(action="keep",reason="synthetic",distinct="yes")
        rows[0]["action"]="holdout"
        with f.open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        self.cli(S/"curate.py","select",audit,chosen,"--confirmed-all")
        # Use a subtype in both WD14 and caption spelling, plus a false positive.
        a, b, c = sorted((chosen/"train").glob("*.txt"))[:3]
        a.write_text("trigger, blue, mosaic_censoring, mosaic censoring, censored")
        b.write_text("trigger, bar_censor, blue")
        c.write_text("trigger, red")
        review = chosen/"censor_review.csv"
        with review.open(encoding="utf-8-sig") as stream:
            tags = list(csv.DictReader(stream))
        def tagfile():
            with review.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(tags[0]))
                writer.writeheader()
                writer.writerows(tags)
        self.assertIn("censor_review", self.cli(*cmd, fails=True))
        tags[0]["decision"] = "mosaic"
        tags[1]["decision"] = "none"
        tags[2]["decision"] = "both"
        tagfile()
        self.cli(*cmd)
        stats = json.loads((run/"dataset_meta.json").read_text())
        self.assertEqual(stats["work_families"], 15)
        self.assertEqual(sorted(stats["effective_images_by_family"].values()), [1]*14+[2])
        subset = run/"subset_filtered"
        self.assertEqual((subset/a.name).read_text().strip(), "trigger, censored, mosaic censoring, blue")
        self.assertEqual((subset/b.name).read_text().strip(), "trigger, blue")
        self.assertEqual((subset/c.name).read_text().strip(), "trigger, censored, bar censor, mosaic censoring, red")
        self.assertIn("mosaic_censoring", a.read_text())
        self.cli(S/"selection.py",run)
        tags[1]["decision"] = "bar"
        tagfile()
        self.cli(S/"selection.py",run,fails=True)
        tags[1]["decision"] = "none"
        tagfile()
        next((chosen/"train").glob("*.txt")).write_text("changed")
        self.cli(S/"selection.py",run,fails=True)
        next((chosen/"train").glob("*.png")).write_bytes(b"changed")
        self.cli(*cmd,fails=True)


    def test_style_mask_and_metadata(self):
        import csv
        raw=self.d/"source"
        raw.mkdir()
        for i in range(3):
            im=Image.new("RGB",(180,180),"white")
            for x in range(0,180,10):
                im.paste((20*i,20,20),(x,0,x+6,82))
                im.paste((20*i,20,20),(x,100,x+6,180))
            im.save(raw/f"{i}.png")
        metadata=self.d/"work.json"
        metadata.write_text(json.dumps({str(i)+".png":dict(work=str(i//2),date="2019-01-01") for i in range(3)}))
        cli=S/"curate.py"
        audit=self.d/"audit"
        self.cli(cli,"scan",raw,audit,"--metadata",metadata)
        data=json.loads((audit/"inventory.json").read_text())
        self.assertIsNone(data["text_model_sha256"])
        self.assertGreaterEqual(len(data["items"][0]["panels"]),2)
        f=audit/"review.csv"
        with f.open(encoding="utf-8-sig") as stream:
            rows=list(csv.DictReader(stream))
        for row in rows:
            row.update(action="holdout",reason="test",distinct="yes")
        rows[0].update(action="mask",boxes="[[2,2,20,20]]")
        def save():
            with f.open("w",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        dst=self.d/"data"
        save()
        self.assertIn("representative",self.cli(cli,"select",audit,dst,"--confirmed-all",fails=True))
        rows[1].update(action="exclude")
        save()
        self.cli(cli,"select",audit,dst,"--confirmed-all")
        with Image.open(next((dst/"train").glob("*.png"))) as im:
            self.assertEqual(im.getpixel((4,4))[3],0)
            self.assertEqual(im.getpixel((40,40))[3],255)
        (raw/"0.txt").write_text("watermark, unfinished")
        report=self.d/"report.json"
        self.cli(S/"audit_dataset.py",raw,"--out",report)
        self.assertEqual(json.loads(report.read_text())["contamination"]["watermark"]["count"],1)


    def test_style_gate(self):
        weight=self.d/"model.safetensors"
        weight.write_bytes(b"model")
        sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        health=self.d/"health.json"
        health.write_text(json.dumps(dict(sha256=sha(weight),nan_inf=0,arch="anima",modules=340)))
        paths=[]
        for seed in range(1,5):
            rows=[]
            for i,key in enumerate(("line","scene")):
                ref=self.d/f"ref-{key}.png"
                Image.new("RGB",(8,8),(0,i,20)).save(ref)
                for strength in (0,0.8):
                    img=self.d/f"{seed}-{key}-{strength}.png"
                    Image.new("RGB",(8,8),(seed,i,int(10*strength))).save(img)
                    rows.append(dict(probe=key,seed=seed*10+i,weight=strength,image=img.name,
                        prompt=key,checkpoint="demo",arch="anima",steps=24,cfg=4,
                        width=8,height=8,negative="",lora_sha256=sha(weight),sha256=sha(img),
                        reference=ref.name,reference_sha256=sha(ref)))
            path=self.d/f"{seed}.json"
            path.write_text(json.dumps(rows))
            paths.append(path)
        cmd=[S/"style_review.py",weight,health,"--strength","0.8","--screen",*paths[:2]]
        self.assertEqual(json.loads(self.cli(*cmd))["action"],"review")
        for path in paths:
            rows=json.loads(path.read_text())
            for row in rows:
                row["checks"]=dict(style="pass",leakage="pass",integrity="pass")
            path.write_text(json.dumps(rows))
        self.assertEqual(json.loads(self.cli(*cmd))["action"],"confirm")
        self.cli(*cmd,"--confirm",*paths[:2],fails=True)
        self.assertEqual(json.loads(self.cli(*cmd,"--confirm",*paths[2:]))["action"],"deliver")
        checks = rows[-1]["checks"]
        def result():
            path.write_text(json.dumps(rows))
            return json.loads(self.cli(*cmd, "--confirm", *paths[2:]))
        checks["control"] = "fail"
        self.assertEqual(result()["action"], "deliver")
        self.assertNotIn("control_notes", result())
        checks["leakage"] = "fail"
        self.assertEqual(result()["action"], "review")
        checks["pollution"] = "pass"
        self.assertEqual(result()["action"], "deliver")
        for field in ("pollution", "style", "integrity"):
            checks[field] = "fail"
            self.assertEqual(result()["action"], "diagnose")
            checks[field] = "pass"
        checks["control"] = "unknown"
        self.assertEqual(result()["action"], "deliver")
        weight.write_bytes(b"other")
        self.cli(*cmd,fails=True)

    def test_custom_style(self):
        probes = self.d / "probes.json"
        probes.write_text(json.dumps({"silhouette": "a crane in flight"}))
        args = [S / "eval_style.py", "--dry-run", "--arch", "anima", "--trigger", "ink",
                "--out", self.d, "--lora", "test.safetensors", "--probes", probes,
                "--weights", "0,1", "--checkpoint", "example.safetensors"]
        plan = self.cli(*args)
        self.assertIn("total=2", plan)
        self.assertIn("ink, a crane in flight", plan)
        self.assertNotIn("1girl", plan)
        probes.write_text('{"../escape": "x"}')
        self.assertIn("probe", self.cli(*args, fails=True).lower())

    def test_tall_style_sheet(self):
        for i in range(8):
            Image.new("RGB", (12, 12)).save(self.d / f"{i}.png")
        out = self.d / "grid"
        self.cli(S / "safe_sheets.py", "--source", self.d, "--out", out, "--cols", 1)
        with Image.open(next(out.glob("*.jpg"))) as im:
            self.assertLessEqual(max(im.size), 1200)


    def test_copy_config(self):
        import shutil
        shared = self.d / "shared.json"
        for source, env in ((M, "MIGRATION_CONFIG"), (S, "STYLE_LORA_CONFIG")):
            copy = self.d / source.parent.name
            (copy / "scripts").mkdir(parents=True)
            shutil.copy(source / "config.py", copy / "scripts")
            (copy / ".shared-config").write_text(str(shared), encoding="utf8")
            check = self.d / "read.py"
            check.write_text("import sys,os\nsys.path.insert(0,sys.argv[1])\nos.environ.pop(sys.argv[2],None)\nfrom config import load_config\nprint(load_config()['anima_unet'])")
            for name in ("first", "second"):
                shared.write_text(json.dumps({"anima_unet": name}))
                self.assertEqual(self.cli(check, copy / "scripts", env).strip(), name)


    def test_feature_review(self):
        report = self.d / "features.json"
        feature = dict(group=1, region="collar", feature="pin", source="stable",
                       visible=["a", "b"], prompts=["pin"], results={"s1": "missing", "s2": "missing"})
        report.write_text(json.dumps([feature]))
        ds = self.d / "dataset"
        ds.mkdir()
        for n in ("a", "b"):
            (ds / (n + ".txt")).write_text("pink hair")
        args = [M / "review_features.py", self.d, report]
        self.assertIn("missing", self.cli(*args, fails=True))
        feature.update(results={"s1": "present", "s2": "occluded"})
        report.write_text(json.dumps([feature]))
        row = json.loads(self.cli(*args))[0]
        self.assertEqual(row["tag_matches"], 0)
        self.assertEqual(row["visible_results"], 1)


    def test_migration_prompt(self):
        (self.d / "author-source.json").write_text('{"source":"test"}')
        (self.d / "groups.json").write_text('{"groups":[{"group":1,"prompt":"pilot","author_prompt":"pilot"}]}')
        w = self.d / "model"
        w.touch()
        self.cli(M / "eval_simple.py", "plan", self.d, w, self.d, "--subject", "1boy, solo",
                 "--strength", "0.65", "--seeds", "42", "--scene", "flying")
        for name in ("teacher", "cand", "ood"):
            plan = json.loads((self.d / (name + "_plan.json")).read_text())
            self.assertEqual(plan["weight"], .65)
            self.assertTrue(plan["allow_custom_weight"])
            self.assertIn("1boy", plan["rows"][0]["prompt"])
            self.assertNotIn("1girl", plan["rows"][0]["prompt"])
        self.assertIn("flying", plan["rows"][0]["prompt"])

    def test_reference_check(self):
        args = [S / "eval_style.py", "--dry-run", "--arch", "sdxl", "--trigger", "ink",
                "--out", self.d, "--lora", "test.safetensors", "--references", self.d]
        self.assertIn("reference", self.cli(*args, fails=True))
        for name in ("front_style", "from_behind", "outfit_ood"):
            Image.new("RGB", (16, 16)).save(self.d / (name + ".png"))
        self.assertIn("total=9", self.cli(*args))


    def test_coverage(self):
        src = self.d / "source.safetensors"
        src.write_bytes((2).to_bytes(8, "little") + b"{}")
        author = self.d / "author.json"
        author.write_text('{"groups":[{"index":1,"text":"pilot"}],"base_index":null}')
        info = json.loads(author.read_text())
        info["sha256"] = hashlib.sha256(src.read_bytes()).hexdigest()
        author.write_text(json.dumps(info))
        req = self.d / "requests.json"
        self.assertIn("outfit_targets", self.cli(M / "plan_dataset.py",src,author,req,fails=True))
        info["outfit_targets"]={"1":TARGET}
        author.write_text(json.dumps(info))
        self.cli(M / "plan_dataset.py", src, author, req, "--subject", "1boy, solo", "--strength", ".7")
        plan = json.loads(req.read_text())
        self.assertIn("1boy", plan["rows"][0]["prompt"])
        self.assertEqual(plan["weight"], .7)
        cur = self.d / "curation.json"
        cur.write_text(json.dumps(dict(min_front_full=5, quota=16)))
        self.assertIn("transfer_review",self.cli(M/"freeze_prodigy.py", self.d, author, cur, self.d/"run", fails=True))
        info["transfer_review"] = dict(evidence="sheet",seeds=[11,12],
            groups={"1":{"default":[True,True],"coat":[True,True],"uniform":[True,True]}})
        author.write_text(json.dumps(info))
        self.assertIn("pass",self.cli(M/"training_plan.py",author,"--check-teacher"))
        error = self.cli(M / "freeze_prodigy.py", self.d, author, cur, self.d / "run", fails=True)
        self.assertIn("front full", error)
        self.assertFalse((self.d / "run").exists())
        cur.write_text(json.dumps({"keep":[plan["rows"][0]["name"]]}))
        row = plan["rows"][0]
        stem = self.d / row["name"]
        Image.new("RGB",(row["width"],row["height"])).save(stem.with_suffix(".png"))
        record = dict(sha256=hashlib.sha256(stem.with_suffix(".png").read_bytes()).hexdigest(),
                      lora_sha256=info["sha256"], seed=row["seed"], prompt=row["prompt"],
                      negative=row["negative"], graph={"1":{"class_type":"LoraLoader",
                      "inputs":{"lora_name":src.name,"strength_model":.8,"strength_clip":.8}}})
        stem.with_suffix(".json").write_text(json.dumps(record))
        err = self.cli(M / "freeze_prodigy.py",self.d,author,cur,self.d/"stale",fails=True)
        self.assertIn("strength mismatch",err)
        self.assertFalse((self.d/"stale").exists())
        record["graph"]["1"]["inputs"].update(strength_model=.7,strength_clip=.7)
        stem.with_suffix(".json").write_text(json.dumps(record))
        self.cli(M/"freeze_prodigy.py",self.d,author,cur,self.d/"matched")
        self.assertEqual(json.loads((self.d/"matched/ledger.json").read_text())[0]["teacher_strength"],.7)


    def test_compare(self):
        for version in ("old", "new"):
            run = self.d / version
            (run / "dataset").mkdir(parents=True)
            (run / "dataset/g01.txt").write_text(version)
            (run / "training-mode.json").write_text(json.dumps({"dim": 32, "name": version}))
        report = json.loads(self.cli(M / "compare_runs.py", self.d / "old", self.d / "new"))
        self.assertEqual(report["captions"], ["g01.txt"])
        self.assertIn("images", report["unavailable"])
        self.assertNotIn("dim", report["training"])
        self.assertEqual(report["captions_counts"]["modified"], 1)


    def test_custom_base_outfits(self):
        (self.d / "author-source.json").write_text('{"source":"test"}')
        (self.d / "groups.json").write_text('{"groups":[{"group":1,"prompt":"pilot","author_prompt":"pilot"}]}')
        w = self.d / "model"
        w.touch()
        self.assertIn("--outfits", self.cli(M / "eval_simple.py", "plan", self.d, w, self.d,
                                            "--base-group", 1, fails=True))
        looks = self.d / "looks.json"
        looks.write_text('{"winter":"winter coat","summer":"linen shirt"}')
        self.cli(M / "eval_simple.py", "plan", self.d, w, self.d, "--base-group", 1,
                 "--subject", "1boy, solo", "--outfits", looks)
        plan = json.loads((self.d / "cand_plan.json").read_text())
        self.assertEqual(len(plan["rows"]), 2)
        self.assertIn("winter coat", plan["rows"][0]["prompt"])
        self.assertIn("linen shirt", plan["rows"][1]["prompt"])
        self.cli(M / "eval_simple.py", "plan", self.d, w, self.d, "--base-group", 1,
                 "--outfits", looks, "--confirm")
        for name in ("cand", "ood"):
            rows = json.loads((self.d / (name + "_plan.json")).read_text())["rows"]
            self.assertEqual(len({r["seed"] for r in rows}),2)


    def test_teacher_default_and_metadata(self):
        meta = {"ss_dataset_dirs": json.dumps({"pilot": {"img_count": 4, "n_repeats": 3}}),
                "ss_tag_frequency": json.dumps({"pilot":{"hat":4, "tree":1}})}
        header = json.dumps({"__metadata__":meta}).encode()
        src = self.d / "source.safetensors"
        src.write_bytes(len(header).to_bytes(8,"little") + header)
        info = self.d / "source.json"
        self.cli(M / "lab.py", "inspect", src, info)
        report = json.loads(info.read_text())["annotation_evidence"]
        self.assertEqual(report["pilot"]["images"],4)
        self.assertEqual(report["pilot"]["repeated"],12)
        self.assertEqual(report["pilot"]["all_image_tags"],["hat"])
        author = self.d / "author.json"
        author.write_text(json.dumps(dict(sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
            groups=[{"index":1,"text":"pilot"}],base_index=None,outfit_targets={"1":TARGET})))
        req = self.d / "requests.json"
        self.cli(M / "plan_dataset.py", src, author, req)
        for path in (req, self.d / "ref_requests.json"):
            plan = json.loads(path.read_text())
            self.assertEqual(plan["weight"],1.0)
            self.assertTrue(plan["allow_custom_weight"])
        pilot = json.loads((self.d / "teacher_probe.json").read_text())
        rows = pilot["rows"]
        self.assertEqual(len(rows),4)
        self.assertEqual(len(set(r["seed"] for r in rows)),2)
        for a,b in zip(rows[::2],rows[1::2]):
            self.assertEqual([a["weight"],b["weight"]],[.8,1])
            self.assertEqual((a["prompt"],a["seed"]),(b["prompt"],b["seed"]))
        self.cli(M / "plan_dataset.py", src, author, req, "--strength", ".7", "--compare-strength", ".6")
        pilot = json.loads((self.d / "teacher_probe.json").read_text())
        self.assertEqual([r["weight"] for r in pilot["rows"]],[.6,.7,.6,.7])


    def test_evidence_gate(self):
        report = self.d / "audit.json"
        img = self.d / "sample.jpg"
        Image.new("RGB",(10,10)).save(img)
        rows = [{"group":"A","case":"front","seed":i,"image":f"{i}.jpg",
                 "checks":{"identity":"pass","shape":"pass"}} for i in [12,13]]
        for i in (12,13):
            Image.new("RGB",(10,10),(100*i%255,0,0)).save(self.d / f"{i}.jpg")
        data = dict(required={"A":{"front":["identity","shape"]}}, seeds=[12,13],
                    candidates={"early":rows,"late":[dict(r,checks={"identity":"pass","shape":"fail"}) for r in rows]})
        for path in (M,S):
            report.write_text(json.dumps(data))
            result = json.loads(self.cli(path / "audit_review.py",report))
            self.assertEqual(result["eligible"],["early"])
            self.assertEqual(result["results"]["late"]["status"],"fail")
        rows[1]["checks"]["shape"]="occluded"
        report.write_text(json.dumps(data))
        self.assertIn("review", self.cli(M / "audit_review.py",report,fails=True))
        rows.pop()
        report.write_text(json.dumps(data))
        self.assertIn("missing",self.cli(M / "audit_review.py",report,fails=True))

    def test_group_range(self):
        (self.d / "dataset.toml").touch()
        images = self.d / "dataset"
        images.mkdir()
        for i in range(20):
            for k in range(16):
                (images / f"g{i+1:02}_{k}.png").touch()
            if i == 0:
                self.single()
            else:
                keys = [str(j+1) for j in range(i+1)]
                author = dict(base_index=None,groups=[dict(index=int(k)) for k in keys],
                              outfit_targets={k:dict(TARGET,reference=f"design-{k}.png") for k in keys},
                              transfer_review=dict(evidence="sheet",seeds=[11,12],
                                                   groups={k:{"default":[True,True]} for k in keys}))
                (self.d / "author-groups.json").write_text(json.dumps(author))
                (self.d / "groups.json").write_text(json.dumps({"groups":[{"group":j+1} for j in range(i+1)]}))
            plan = json.loads(self.cli(M / "train.py",self.d,"--plan-only"))
            self.assertEqual(plan["groups"],i+1)
            self.assertEqual(plan["total_steps"],16*(i+1)*20)
            self.assertEqual(plan["dim"],32)
            self.assertEqual(plan["extrapolated"],i+1 not in (5,6))
            self.assertFalse(plan["blocked"])
            self.assertEqual(plan["checkpoint_steps"],[16*(i+1)*e for e in (4,8,12,16,20)])
        author["transfer_review"]["groups"]["20"]["default"][1]=False
        (self.d / "author-groups.json").write_text(json.dumps(author))
        self.assertIn("group 20",self.cli(M / "train.py",self.d,"--plan-only",fails=True))
        self.assertFalse((self.d / "weights").exists())


    def test_migration_eval_default(self):
        (self.d / "author-source.json").write_text('{"source":"test"}')
        (self.d / "groups.json").write_text('{"groups":[{"group":1,"prompt":"pilot","author_prompt":"pilot"}]}')
        w = self.d / "model"
        w.touch()
        self.cli(M / "eval_simple.py", "plan", self.d, w, self.d)
        for name in ("teacher", "cand", "ood"):
            self.assertEqual(json.loads((self.d / (name + "_plan.json")).read_text())["weight"], .8)
        self.assertEqual((M / "audit_review.py").read_bytes(), (S / "audit_review.py").read_bytes())
        self.assertEqual((M.parent/"references/validation.md").read_bytes(),
                         (S.parent/"references/validation.md").read_bytes())


    def test_outfit_comparison(self):
        data = dict(seeds=[1,2,3,4], required={"one":{}}, candidates={"teacher":[],"target":[]})
        for case, counts in (("default",(4,4)),("side",(4,2)),("outdoor",(1,3))):
            data["required"]["one"][case]=["identity","outfit","leak_free"]
            for name, hits in zip(data["candidates"],counts):
                for seed in data["seeds"]:
                    path = self.d / f"{name}-{case}-{seed}.png"
                    Image.new("RGB",(4,4),(len(data["candidates"][name]),hits,int(name=="target"))).save(path)
                    data["candidates"][name].append(dict(group="one",case=case,seed=seed,image=path.name,
                        checks=dict(identity="pass",outfit="pass" if seed<=hits else "fail",leak_free="pass")))
        report = self.d / "review.json"
        cmd = [M / "compare_outfits.py",report]
        report.write_text(json.dumps(data))
        self.assertIn("side",self.cli(*cmd,fails=True))
        for row in data["candidates"]["target"][4:8]:
            row["checks"]["outfit"]="pass"
        report.write_text(json.dumps(data))
        self.assertIn("teacher",self.cli(*cmd,fails=True))
        for row in data["candidates"]["teacher"]:
            row["checks"]["outfit"]="pass"
        report.write_text(json.dumps(data))
        self.assertIn("target",self.cli(*cmd,fails=True))
        for row in data["candidates"]["target"]:
            row["checks"]["outfit"]="pass"
        report.write_text(json.dumps(data))
        result = json.loads(self.cli(*cmd))
        self.assertEqual(result["cases"]["outdoor"]["status"],"pass")
        data["candidates"]["target"].pop()
        report.write_text(json.dumps(data))
        self.assertIn("missing",self.cli(*cmd,fails=True))


if __name__ == "__main__":
    unittest.main()
