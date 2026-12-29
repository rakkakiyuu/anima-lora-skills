# 画风 LoRA 使用说明

[English](usage.md) · [简体中文](usage.zh-CN.md) · [日本語](usage.ja-JP.md)

所有命令从解压后的 style-lora-training 目录运行。示例中的 originals、review、selected、run 代表你自己指定的本地目录，建议放在代码仓库外。路径有空格时加引号。使用有授权的作品，原图只读。以下步骤不会启动训练。

## 1. 建立清单

使用 Python 3.10 或更新版本的独立虚拟环境。单技能安装时将 config.example.json 复制为 config.json，按实际环境填写。完整仓库安装可使用共享配置。只审图无需模型或 GPU。

```sh
python -m pip install -r requirements.txt
python -B scripts/curate.py scan originals review
```

有日期或差分时建议在扫描命令末尾追加 `--metadata works.json`。[格式示例](curation.md)中各键为相对原图目录的路径，同一作品的不同版本填相同的 work。同一投稿可能包含独立作品，先核对来源再归组。没有可靠日期可填空字符串。可选文字定位需安装 `python -m pip install -r requirements-ocr.txt`，扫描时追加 `--text-model detector.onnx` 并自行提供可信的 PP-OCRv3 DB 模型。

打开 review/review.html，对照原图查看日期、无日期作品、分组和变化候选。比较同题材跨时期与同期不同题材的线条、形体、配色、光影和质感。避免把扫描质量、媒介或题材变化当成画风演变。展示样例和不确定处，等用户选定时期、视觉组或全部范围。已有明确选择就沿用。无法判断时保留待审。

## 2. 筛选和保留差分

编辑 review/review.csv，填写 action 和 reason。可选 keep、exclude、holdout 或 crop。遮罩仅在明确要求且后端支持时用 mask。按[坐标规范](curation.md)填写 boxes。对水印、字幕、气泡、拼版、漫画边框检查原尺寸。优先用干净版本或独立完整分格，遮挡严重的排除。根据目标区分有意的线稿、留白和未完成稿。检测结果只作提示。

小样本中，即使只有局部变化，只要表情、动作、衣物结构、光影等带来可学习的新信息，就可以保留。同一作品保留的每行都填 distinct=yes 并写明差异，全部放在同一侧。重编码、尺寸变化、仅水印变化优先取一个干净版本。相似哈希只供复核，避免使用 prepare_raw.py 的有损选项 --dupe-dist。留出独立作品用于验收，禁止同源跨集。

```sh
python -B scripts/curate.py select review selected --confirmed-range 2020-01-01 2022-12-31
```

日期仅为示例，替换为用户确认的起止日期，包含两端，不含无日期图。若用户已确认全部作为候选池，可将范围参数及日期换为 `--confirmed-all`，手动排除非目标组。

## 3. 复核标注

逐张检查 selected/train 下最终图和同名 UTF-8 txt，触发词放首位，逗号分隔。裁切后按实际内容重标。可用外部 WD14 辅助。检查 selected/censor_review.csv 每行的 decision，勿改文件名和哈希。

|填写值|冻结标注|
|---|---|
|mosaic|censored 和 mosaic censoring|
|bar|censored 和 bar censor|
|both|上述三项|
|generic|确认存在遮挡但类别不明，仅 censored|
|none|移除上述三项误标|
|空白|未发现相关内容且无上述标签时原样保留|

只标实际的审查遮挡，普通像素画、低清压缩或装饰纹理不自动归类。已有上述标签却未复核会阻止冻结。漏标要手动填写，脚本不自动识别马赛克。确认有遮挡时会去重并移除冲突的 uncensored。原始标注不改动。

## 4. 冻结和预览

```sh
python -B scripts/audit_dataset.py selected/train --out review/audit.json
python -B scripts/freeze_dataset.py selected/train --out run --arch anima --no-shuffle
python -B scripts/selection.py run
python -B scripts/preflight.py --arch anima
python -B scripts/train.py run --arch anima --name style_trial
```

冻结至少需要 16 张合格训练图和独立留出。检查 run/dataset_meta.json 的 work_families 和 effective_images_by_family，后者包含重复采样。差分过多时只留信息增量大的版本，避免同一作品主导训练。冻结后改图、改标注或改复核表需重新冻结。旧版缺少复核表时重新 select 到空目录，核对标注后再冻结。

最后两步需配置兼容的训练后端、解释器及模型路径，详见[运行手册](runbook.md)。SDXL 将架构改为 sdxl，省略 --no-shuffle。计划预览后另行取得训练授权。验收对照留出作品检查画风、污染和画面完整性，提示词控制单独记录。
