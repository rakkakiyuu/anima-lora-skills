# 特征证据与跨轮比较

在任务目录记录各组的稳定特征、允许的变体和可见角度。按原始资料与多种子对照确认，单张参考图只能提出候选。检查可见区域，尤其是轮廓、颜色分区、局部装饰、左右关系和标识位置。不要把源模型的合法变体删光。

## 训练前

`plan_dataset.py` 默认 18 个槽位，可用 `--per-group 12..18` 和 `--artists` 调整。冻结时标准预设可在 curation.json 写入 `"min_front_full": 3`。省略时不设最低值。脚本只统计计划中的 full body 与 straight-on，需人工核对成图，使用 framing_override 和 angle_override 修正偏差。

## 训练后

例如某组的可见装饰可在任务目录 features.json 记录为

```json
[{"group":1,"feature":"pin","region":"collar","source":"stable","visible":["g01_s01","g01_s02"],"prompts":["brooch"],"results":{"s1":"present","s2":"occluded"}}]
```

运行 `python -B scripts/review_features.py RUN features.json`。visible 填实际看见特征的训练图文件名（不含扩展名）。prompts 是可选的标签别名，按完整逗号分隔标签统计。零次匹配仅提示检查标注，不能证明训练失败。source 取 stable、variant、uncertain。结果按种子填 present、missing、occluded 或 uncertain。稳定项缺少证据、有缺失或待判结果时退出 1 等待复查。脚本不识图，退出 0 也不证明完整还原。

`eval_simple.py plan` 用 `--scene` 选择陌生场景，用 `--seeds 920301` 先筛查，再在独立目录增加种子验证疑点。单个种子不证明稳定。完整对照默认两个种子。大拼图用于定位，细节用各组独立预览 `compare_gXX.jpg` 核对（总图高度超 1200 时自动生成）。

`python -B scripts/compare_runs.py RUN_A RUN_B --eval EVAL_A EVAL_B` 按名称与 SHA256 比较 PNG 和标注，分列增删与同名修改，报告训练记录与验收计划的变化字段。缺文件标为 unavailable。改名计作删除及新增。先用已有权重固定提示词、种子和推理参数复核。多项同时变化时，不归因于单项。
