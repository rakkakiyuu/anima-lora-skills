---
name: lora-cross-model-migration
description: 将 SDXL / Illustrious / Pony 人物 LoRA 迁移到 Anima：提取作者原始触发词、用 24 位经视觉审查的 Danbooru 多画师池生成高分辨率多景别多光影母图、用 WD14 + 人工核对补充增量服装细节、按任务规模动态匹配 Pure DiT + Prodigy 训练步数，并在 0.8 权重下完成全组对照验收与导出。单纯查询标签时只读文件头。
---

# SDXL / Illustrious / Pony → Anima 人物 LoRA 迁移

将 SDXL / Illustrious / Pony 人物（单衣装或多衣装）LoRA 迁移为 **Anima (`anima-base-v1.0.safetensors`)** LoRA，目标是在默认 **0.8** 推理权重下完整还原所有衣装与角色特征，且不抢占/压制外部画风 LoRA。

所有本机路径与模型文件名统一由根目录 `config.json`（参考 `config.example.json`）或 `MIGRATION_*` 环境变量配置，脚本中无硬编码路径。

## 执行标准

先读 [实验与验收标准 v1.0](references/validation.md)。默认预设与示例数字均服从该标准。先查源、再筛教师、后冻结，最后独立确认。没有训练授权时仅做只读分析或获准的规划和快检。
- `lab.py inspect` 的 `annotation_evidence` 按原目录记录标签频率线索。不要将它当成原图。
- 先审查 `teacher_probe.json`，按组比较两个权重、两个种子。不得直接把快检图混入训练。选定后重新生成母图计划。
- 先读[造型准入与选参](references/training-parameters.md)。无明确服装基准即不合格。先填写 outfit_targets，再核对教师小样并填写 transfer_review。任一必测项不稳即停止迁移。
- 默认 Dim 32 / Alpha 16，20 轮 cosine，每 4 轮留档。组数决定步数，不触发强制升秩。筛查和独立复核都用 eval_simple.py plan 的 --confirm 与不同种子。用 checkpoint_review.py 检查两阶段证据，只有 deliver 且人工核对通过才能交付。不要把中间检查点当成独立短计划。
- 正式确认用 `eval_simple.py plan ... --confirm`，选用新种子；再用 `audit_review.py` 复核声明范围。验收不全须列出未测组。

## 先判断适用范围

以下数字与场景是 Anima 人物迁移预设。先从作者资料与多个种子提取稳定特征、允许的变体和未确认项。每项记位置、可见角度和样本。身份、服装结构和装饰应稳定，动作和环境允许变化。不要把某个角色的局部修正写进公共规则。非标准体型或非人物任务先检查构图、负向和底模兼容性，无法覆盖时说明限制。
母图与验收计划均可用 `--subject` 与 `--strength`，母图从 1.0 起测，验收默认 0.8，同阶段保持一致。导出时使用验收的 `--strength`。优先记录实际使用的参数，避免用新默认值解释旧产物。详见 [实证检查](references/evidence.md)。

## 多衣装预设

1. **三层提示词结构**：
   - **作者原始层**：完整保留作者发布的触发词，不改写、不删减（存在 `.civitai.info` 时严格逐字核验；无伴生文件时支持在 `author.json` 中手动声明分组）。
   - **Layer 1（推理 & 导出触发词，`groups.json`）**：`作者原始触发词` + 经 WD14 **并对照无画师基准图（`REF`）核对补全**的增量细节（补齐原词漏写的外貌/发型、关键配色与版型结构；当衣装核心版型/长度与目标底模常见默认先验相悖时显式补齐版型锚定词；当作者原词使用宽泛上位词而 `REF` 与多数母图呈现稳定具体形态时补齐对应子类词；避免固化画师带偏特征、避免无部位限定的泛印花词、避免用隐含双边对称语义的词描述不对称结构件，不堆砌同义或冲突词）。**推理与导出只用 Layer 1。**
   - **Layer 2（训练 `.txt` 标注）**：`Layer 1` + 画面实测构图/动作/场景光影标签 + **该张母图对应的独立 Danbooru 画师 tag**（母图生成时置后降权为 `(artist_tag:0.50)`，只扰动笔触上色不涂抹源 LoRA 微细节；**绝不把画师 tag 写入推理与导出提示词**）。
2. **无画师基准对照 + 24 位经视觉审查的 Danbooru 画师池 + 低方差全入镜母图（缺口精准补出）**（教师底模 + 原 LoRA 起测 `1.0` 权重）：
   - `plan_dataset.py` 伴生生成每组 1 张**无画师纯源 LoRA 基准计划**（`ref_requests.json`），供 Step 3 拼图置顶对照，辅助视觉筛图（不可仅凭 `.wd14` 替代看图）、严格控方差与核对补词（`extras`）。
   - 内置 24 位经视觉审查的全彩 Danbooru 画师池（[references/danbooru_artists.json](references/danbooru_artists.json)，零水印、无 Q 版畸变、无强蓝偏），默认后置权重降为 `0.50` 护住微细节，单套衣装内 1:1 不重复，多套之间严格均分。
   - 每组生成 18 张（**严格控制组内母图低方差一致性**：视觉剔除任何版型漂移、少部件或与 `REF`/多数母图不一致的离群图，保留最干净统一的 **15–16 张/组**，所有组严格等额，且**每组保留的正面全身图不得少于 3 张**），采用 4 桶大主体画幅 `~896px`（`768×1024`×8 + `832×960`×6 + `896×896`×3 + `1024×768`×1，每张人物占满画面主体，杜绝小人远景）。
   - **去方差缺口补出闭环**：不因源权重自身未锁死的随机浮动属性整组盲目重出；但**当严控方差剔除离群图后某组有效张数低于目标 `quota`（或正面全身图低于 3 张）时，必须用 `plan_dataset.py --topup` 仅对缺口槽位换新种子与该组未使用画师补出**，`render.py` 自动跳过未改动的合格图、只重渲缺口槽，重复复核直至所有组母图方差稳定且达到统一 `quota`。
   - **全身加权正背为主 + 少量侧视 + 纯净低方差棚拍**：`8 full body`（`4 正 + 3 背 + 1 侧`）+ `6 cowboy shot`（`3 正 + 2 背 + 1 侧`，无低质背身坐姿）+ `4 upper body`（`2 正 + 1 背 + 1 侧`），全组保持 **`9 正 + 6 背 + 3 侧`**（不加易切头的 `close-up`/`face focus` 与易毁版型的 `thighs`/`feet`），确保全身版型轮廓、下装细节、背面结构与小面积特征元素均有充分的正/背面全身监督；背景采用 **89% 白/浅灰棚拍（8 白 + 8 灰，白灰交替保浅色衣装轮廓）+ 2 张极简柔光虚化**（零杂乱家具/文字），负向显式加 `distant, wide shot, small figure, head out of frame, cropped head`（仅屏蔽露点与显式 NSFW）。
3. **Pure DiT + Prodigy + `multires_noise`（防多衣装欠训）**：
   - **只训 DiT（280 个模块）**，启用 `--network_train_unet_only --cache_text_encoder_outputs --cache_text_encoder_outputs_to_disk`；**不训 Qwen3 TE，不训 LLM Adapter**（防止跨衣装串色）。
   - 优化器与噪声：**`Prodigy`**（`lr=1.0, d_coef=2.0, decouple=True, weight_decay=0.01, use_bias_correction=True, safeguard_warmup=True, betas=0.9,0.99, lr_scheduler=cosine`）+ **`multires_noise_iterations=6, multires_noise_discount=0.3` + `noise_offset=0.03`** + `timestep_sampling=sigmoid` + `caption_dropout_rate=0.05` + `shuffle_caption=false`。
   - 仅用 `train.py RUN --plan-only` 或 `train.ps1 -Run RUN -PlanOnly` 预览同一份计划。blocked 为真不得训练。训练须明确授权。
4. **默认 `0.8` 权重对照验收与有边界迭代闭环**：
   - 完整衣装组做 2 个未见种子并排对照（`Teacher 0.8 | Anima 0.8`，含 `1girl, solo` 锚定与 `2girls, multiple girls` 负向，Anima 仅用 Layer 1）生成 `compare_all.jpg`；抽样 1–3 组做实景 OOD 测试生成 `ood_check.jpg`。
   - **验收**：逐组复核角色、主版型、局部位置与跨场景表现。用 `review_features.py` 检查可见样本与标注，遮挡不计失败。权重非有限值、架构不兼容须停止。能量与峰值仅供诊断，不代替视觉验收。
   - **诊断与有界迭代**：未达标时先按根因分诊（母图方差/全身覆盖不足 → `--topup` 局部补槽；Layer 1 词条缺锁/冲突 → 修正 `extras`；权重能量偏低 → 先比较早晚检查点与实图；源 `REF` 自身不稳定 → 止损汇报），单任务训练上限 **3 轮**（与 `train.py` 熔断一致）；默认先汇报缺陷与修复方案待用户确认，仅在用户明确授权“自主迭代至达标”时自动续训。

## 扩展模式分支（按源 LoRA 特性选择）

底层训练架构不变，仅调整母图与打标策略（`render.py` 支持 `allow_custom_weight` / 行级 `weight`，`freeze_prodigy.py` 原生支持 `row_extras` / `row_omit`，详见 [references/runbook.md](references/runbook.md) 附录）：

1. **只接受有明确衣装依据的角色造型。** 禁止用临时换装替代原造型验收。
2. **自带独自画风的源 LoRA（如动画截屏类 `anime screencap`）**：
   - **双轨画风开关**：50/50 拆轨——Track A 原画风出图 + `.txt` 保留画风 tag（无外部画师），Track B 去画风 tag（通过 `row_omit`）+ 24 画师池出图 + `.txt` 写画师 tag；快筛仅在 **1 组 × 1 种子** 上加测单行三联对比（`-tag` / `+tag` / `-tag + 1 个外部画风 LoRA 0.8`，共 +3 张），不做多画风笛卡尔积。已知边界：Pure DiT 自注意力层无文本开关，且强画风源 LoRA 在 Track B 难以被后置画师完全洗净，关 tag 叠外部画风 LoRA 时仍会有轻度原作风拉平；
   - **降低外部画风干扰**：不混 Track A，母图降源 LoRA 权重（`0.6–0.7`）+ 强画师/风格洗净并目视确认脱画风后再训；
   - **纯保留独自画风**：全量原画风出母图（不用 24 画师池，`.txt` 不写画风剥离词）。

## 硬约束

- **工作目录隔离**：每次迁移的临时脚本、母图、训练与评测产物统一放独立工作目录（默认 `config.json` 中 `work_root` 下的 `<task>`），不污染代码仓库。
- **独立 ComfyUI 实例**：ComfyUI 仅由 `render.py` 在独立端口（默认 `18281`）临时启动并在结束时自动关闭，训练前必须确认 GPU 空闲。
- 标准冻结器仍要求各组等额。母图数量和角度应先按可见特征规划，若某组不够，优先补该组。仅在任务需要时通过 `curation.json` 设置 `min_front_full`。
- **导出/入库需确认**：默认先交付 `compare_all.jpg`、`ood_check.jpg` 与权重体检结果；仅在用户批准后执行 `scripts/export_bundle.py --write`（或可选 `integrations/sd_studio_install.py --install`）。
- **只查标签时**：仅调用 `scripts/lab.py inspect`（纯标准库只读文件头与可选 `.civitai.info`），不要启动 ComfyUI 或建训练目录。

## 执行步骤

完整命令与 JSON 模板见 [references/runbook.md](references/runbook.md)（与下方 `Step 0 ~ Step 7` 一一对应）。

- **Step 0**：复制 `config.example.json` 为 `config.json`（或配置 `MIGRATION_*` 环境变量），运行环境检查 (`scripts/preflight.py`) 并建立独立任务目录。
- **Step 1**：解析源 LoRA (`scripts/lab.py inspect`)，编写 `author.json`。
- **Step 2**：规划并渲染多画师母图 + 无画师基准图 (`scripts/plan_dataset.py` → `scripts/render.py` 分别渲染 `requests.json` 与 `ref_requests.json`)。
- **Step 3**：置顶 `REF` 视觉控方差审查与 WD14 细节发现 (`scripts/sheet.py --ref-dir --per-group-dir` + `scripts/wd14_tags.py`)，编写 `curation.json`；若严控方差后有组不足目标 `quota`，用 `scripts/plan_dataset.py --topup` + `render.py` 仅对缺口槽位补出并复审，直至全组低方差稳定达标。
- **Step 4**：冻结三层训练集 (`scripts/freeze_prodigy.py`)，生成 Layer 1 `groups.json` 与 Layer 2 `.txt`。
- **Step 5**：按任务规模动态匹配训练与权重审计 (`scripts/train.py` 或 Windows `scripts/train.ps1` → `scripts/weights.py`)。
- **Step 6**：0.8 权重对照验收与分诊迭代 (`scripts/eval_simple.py plan` → `scripts/render.py` → `scripts/eval_simple.py sheet`)，逐组核对 `compare_all.jpg`、原尺寸 `cand/*.png` 与 `ood_check.jpg`，未达标时按根因局部返工（最多 3 轮）。
- **Step 7**：可选导出 (`scripts/export_bundle.py` dry-run → `--write`，或 `integrations/sd_studio_install.py`)。

## Optional checkpoint pause

After explicit training authorization, add `--pause-for-review` to train.py (PowerShell `-PauseForReview`). Preview with `--plan-only`. See references/training-parameters.md for the single-process protocol. Waiting retains GPU memory. Default runs continue without waiting.
