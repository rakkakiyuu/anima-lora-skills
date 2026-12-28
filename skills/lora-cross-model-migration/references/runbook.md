# SDXL / Illustrious / Pony → Anima 人物 LoRA 迁移操作手册

本手册给出端到端可执行命令（以 PowerShell 为例，Linux/macOS 直接将变量替换为 shell 语法并调用同款 Python 脚本即可）。首次使用前请在仓库根目录将 `config.example.json` 复制为 `config.json` 并填好本机路径（`config.json` 已加入 `.gitignore`），或使用 `MIGRATION_*` 环境变量配置。

```powershell
$SKILL = "<path-to-lora-cross-model-migration>"
$CFG   = Get-Content "$SKILL\config.json" -Raw -Encoding utf8 | ConvertFrom-Json

$WORK_ROOT = if ($CFG.work_root) { $CFG.work_root } else { "./work" }
if (-not [System.IO.Path]::IsPathRooted($WORK_ROOT)) { $WORK_ROOT = Join-Path $SKILL $WORK_ROOT }
$WORK      = Join-Path $WORK_ROOT "migrate_<char>"

$PY_VENV   = $CFG.python_venv
$PY_COMFY  = $CFG.comfyui_python
$PY_TRAIN  = $CFG.python_train
$SRC_LORA  = "<path-to-source-character-lora>.safetensors"
```

---

## Step 0: 环境预检与建目录

```powershell
New-Item -ItemType Directory "$WORK\teacher", "$WORK\eval" -Force | Out-Null
& $PY_TRAIN -B "$SKILL\scripts\preflight.py"
```

确认输出 `preflight OK`（会同时校验训练包、工具 venv 依赖、ComfyUI 及教师/Anima 全套模型路径）。

---

## Step 1: 解析源 LoRA 并编写 `author.json`

`lab.py inspect` 仅依赖 Python 标准库，只读 `.safetensors` 文件头与可选 `.civitai.info`：

```powershell
& $PY_VENV -B "$SKILL\scripts\lab.py" inspect "$SRC_LORA" "$WORK\source_inspect.json"
```

根据 `source_inspect.json` 编写 `$WORK\author.json`：
- **有 `.civitai.info` 时**：`groups` 逐字照抄 `published` 中每组（`groups.py` 会做严格逐字核验）。
- **无 `.civitai.info` 时**：`version` 填 `null`，在 `groups` 中按 `1..N` 手动填入角色与衣装触发词（`groups.py` 会自动切换为手动分组校验）。
- **可选定向属性修正（`tag_overrides`）**：若用户明确要求在迁移时修改源作者的个别外貌/属性词，可在 `author.json` 顶层声明 `"tag_overrides": {"<old_tag>": "<new_tag>"}` 并在 `groups` 中使用替换后的文本；`groups.py` 仍会对其余全部作者原词做严格逐字核验，仅做干净的正向替换，不向负向提示词注入额外压制词。
- 若每组均含服装则 `base_index: null`。

```json
{
  "sha256": "<from source_inspect.json>",
  "version": "<from source_inspect.json or null>",
  "base_index": null,
  "supplements": {},
  "description_exclusions": {},
  "groups": [
    { "index": 1, "text": "<exact published[0] or manual trigger group 1>" },
    { "index": 2, "text": "<exact published[1] or manual trigger group 2>" }
  ]
}
```

---

## Step 2: 规划并渲染多画师母图 + 无画师基准图（固定 0.8 权重）

`plan_dataset.py` 自动从 `references/danbooru_artists.json`（24 位经视觉审查的高质量全彩 Danbooru 画师池，默认权重 `0.50` 护住微细节）为单套衣装分配 1:1 不重复画师并在多套之间严格均分，按 **89% 白/浅灰棚拍（8 白 + 8 灰）+ 2 极简柔光虚化**、4 桶大主体画幅（`768×1024`×8 + `832×960`×6 + `896×896`×3 + `1024×768`×1）与**全身加权正背三视图矩阵**（`8 full body [4正+3背+1侧] + 6 cowboy shot [3正+2背+1侧] + 4 upper body [2正+1背+1侧]`，全组 `9 正 + 6 背 + 3 侧`；淘汰低质背身坐姿，不加易切头 `close-up` 与毁版型 `thighs`/`feet`，负向显式加 `distant, wide shot, small figure, head out of frame, cropped head` 并仅屏蔽露点与显式 NSFW）生成每组 18 张 `~896px` 规划，并同时输出同目录 `ref_requests.json`（每组 1 张**无画师纯源 LoRA 基准图**，用于 Step 3 对照）：

```powershell
& $PY_VENV -B "$SKILL\scripts\plan_dataset.py" "$SRC_LORA" "$WORK\author.json" "$WORK\teacher\requests.json" --per-group 18
& $PY_COMFY -B "$SKILL\scripts\render.py" "$WORK\teacher\ref_requests.json" "$WORK\teacher_ref"
& $PY_COMFY -B "$SKILL\scripts\render.py" "$WORK\teacher\requests.json" "$WORK\teacher"
```

> 不要因源 LoRA 本身未锁死的随机浮动属性整组盲目重出母图；但若 Step 3 严控母图方差剔除离群图后出现某组有效张数不足目标 `quota`（或正面全身图低于 3 张），则按 Step 3 第 4 步用 `--topup` 精准补出缺口槽位。

---

## Step 3: 置顶 `REF` 母图拼图审查 + WD14 增量细节发现（补提示词步骤）

1. 生成母图总览拼图与**逐组高清单图**（`--ref-dir` 自动把每组无画师基准图 `REF gXX` 置顶在首格，方便直接核对发型、版型、主色与印花）：

```powershell
& $PY_VENV -B "$SKILL\scripts\sheet.py" "$WORK\teacher" "$WORK\teacher_sheet.jpg" --cols 6 --ref-dir "$WORK\teacher_ref" --per-group-dir "$WORK\teacher_groups"
```

2. 运行离线 WD14 标注器，发现每组 `>=50%` 母图稳定出现、但作者触发词未写出的外貌/服装/配色/结构标签：

```powershell
& $PY_VENV -B "$SKILL\scripts\wd14_tags.py" "$WORK\teacher" "$WORK\author.json" "$WORK\wd14_missing.json"
```

3. 编写 `$WORK\curation.json`（**必须逐组目视对照 `$WORK\teacher_groups\gXX.jpg` 首格 `REF`，不可仅靠 `.wd14` 替代看图**）：
   - `quota`：每组保留的统一张数（推荐 `15` 或 `16`，最低不低于 `12`，**所有组严格相同**）。
   - `reject`：**将“压低组内母图方差”列为第一原则**——结合目视审查与单图 `.wd14`，剔除双人（`2girls` / `multiple girls`）、气泡（`speech bubble`）、文字/水印、黑白/Q 版、切头切眼多手、白画框/纯彩底，以及**任何明显版型漂移、主体结构件缺失、局部景别中与 `REF` 剪裁/遮盖范围冲突，或偏离 `REF` 与组内高频一致特征的离群图**；**每组最终保留的正面全身图不得少于 3 张**（若剔除离群图后不足 3 张，必须对缺口正面全身槽位 `--topup` 补齐，不可仅靠半身图凑足 `quota`）；**不对称一致性审查聚焦于主轮廓/大面积结构件**（剔除明显镜像反转或被拉成双边对称的离群样本），**避免对背面/侧面视角下正面微小饰品的自然物理遮挡或固有微小浮动过度剔除**。
   - `framing_override`：若某图实测景别与计划不符则在此修正。
   - `extras`（**本步骤即补齐提示词的关键环节**）：结合 `wd14_missing.json` 并**对照 `REF` 基准与保留母图的真实共识**，补齐作者原词漏写的外貌/发型特征、关键配色与版型结构（当衣装核心版型/长度容易被目标底模默认先验拉偏时，显式补齐对应的版型锚定词；当作者原词使用宽泛上位类别词、而 `REF` 与多数母图形态稳定一致时，补齐具体子类词以收紧目标底模抽样空间）；避免写无部位限定的泛印花词（防止印花移位或跨组串贴），避免用隐含双边对称语义的服饰词描述不对称结构件，不堆砌同义或冲突词；严禁写入画师名、背景、构图、姿势、画质、表情或 `1girl`/`solo`（`freeze_prodigy.py` 会自动拦截非法标签）。
   - 可选 `row_extras` / `row_omit`：按图片名仅作用于 Layer 2 `.txt` 的增量/移除标签（用于 Identity-Only 临时服装解耦或 Dual-Track 画风轨切换）。

4. **去方差后缺口精准补出（闭环直至方差稳定达标，单组封顶最多 2 轮）**：若严格剔除方差离群图后，存在分组可用张数低于目标 `quota`（如低于 `15` 或 `16`），用 `--topup` **仅对缺口组的被剔除槽位换新种子与未使用画师重渲**（`render.py` 自动跳过全部已合格的槽位，零重复开销），刷新拼图与 WD14 复核后更新 `curation.json`，直至所有组低方差样本数稳定达标；**单组 `--topup` 最多执行 2 轮**——若源 LoRA 本身在背面小饰品上存在固有浮动，直接择优保留最干净样本冻结，严禁陷入循环重渲。

```powershell
# 自动识别所有可用张数 < quota 的分组，仅对其 reject 槽位换种子与未使用画师（也可用 --slots g03_s04 ... 指定）
& $PY_VENV -B "$SKILL\scripts\plan_dataset.py" --topup "$WORK\teacher\requests.json" --curation "$WORK\curation.json"
& $PY_COMFY -B "$SKILL\scripts\render.py" "$WORK\teacher\requests.json" "$WORK\teacher"
& $PY_VENV -B "$SKILL\scripts\sheet.py" "$WORK\teacher" "$WORK\teacher_sheet.jpg" --cols 6 --ref-dir "$WORK\teacher_ref" --per-group-dir "$WORK\teacher_groups"
& $PY_VENV -B "$SKILL\scripts\wd14_tags.py" "$WORK\teacher" "$WORK\author.json" "$WORK\wd14_missing.json"
```

```json
{
  "quota": 16,
  "reject": ["g01_s05"],
  "framing_override": {},
  "extras": {
    "1": ["detached sleeves", "thighhighs"],
    "2": ["plaid skirt", "black choker"]
  }
}
```

---

## Step 4: 冻结三层训练集

```powershell
& $PY_VENV -B "$SKILL\scripts\freeze_prodigy.py" "$WORK\teacher" "$WORK\author.json" "$WORK\curation.json" "$WORK\run1"
```

输出说明：
- `$WORK\run1\groups.json`：Layer 1 推理与导出触发词（`作者原始触发词 + extras`，不含画师 tag 与场景词）。
- `$WORK\run1\dataset\*.txt`：Layer 2 训练标注（`Layer 1 + 可选 row_extras/row_omit + 构图/姿势/光影场景 + 该张母图对应的独立 Danbooru 画师 tag`）。
- `$WORK\run1\dataset.toml`：`896×896` 分桶、`shuffle_caption = false`、`caption_dropout_rate = 0.05`。

---

## Step 5: 按任务规模动态匹配 Pure DiT + Prodigy 训练与权重审计

`train.py`（跨平台）与 `train.ps1`（Windows PowerShell 包装器）自动读取 `config.json` 或 `MIGRATION_*` 环境变量，按统一公式匹配容量与连续步数下限（无经验凑数断点）：
- **秩容量**：`dim = clamp(ceil((16 + 4*N)/16) * 16, 32, 96)`、`alpha = dim // 2`（每 4 组等距 `+16`：`1–4` 组 `32/16`、`5–8` 组 `48/24`、`9–12` 组 `64/32`、`13–16` 组 `80/40`、`17–20` 组 `96/48`）；
- **轮数**：由 `total_steps >= 300`（Prodigy 预热下限）与 `steps_per_group = min(300, 180 + 20*N)`（跨组抗遗忘曝光）两条连续约束推导出 `epochs = ceil(max(300/N, min(300, 180 + 20*N)) / imgs_per_group)`（`<16 ep` 每 2 ep 存档，`>=16 ep` 每 4 ep 存档）：

```powershell
# 跨平台推荐写法（Windows / Linux / macOS 通用）
& $PY_TRAIN -B "$SKILL\scripts\train.py" "$WORK\run1" --name "<char>_anima_prodigy"

# 或 Windows PowerShell 快捷封装（参数等价）
# powershell -NoProfile -ExecutionPolicy Bypass -File "$SKILL\scripts\train.ps1" -Run "$WORK\run1" -Name "<char>_anima_prodigy"

& $PY_VENV -B "$SKILL\scripts\weights.py" "$WORK\run1"
```

健康经验值参考：Pure DiT `280` 模块、全有限值、全范围统一每组有效能量 `eff2_per_group >= 1.5`（低于下限 `weights.py` 标 `[LOW_ENERGY]` 提示微细节欠训）、峰值 `max_up <= 0.035`。

---

## Step 6: 0.8 权重对照验收与有边界迭代

```powershell
$WEIGHT = "$WORK\run1\weights\<char>_anima_prodigy.safetensors"

& $PY_VENV -B "$SKILL\scripts\eval_simple.py" plan "$WORK\run1" "$WEIGHT" "$WORK\eval"
& $PY_COMFY -B "$SKILL\scripts\render.py" "$WORK\eval\teacher_plan.json" "$WORK\eval\teacher"
& $PY_COMFY -B "$SKILL\scripts\render.py" "$WORK\eval\cand_plan.json" "$WORK\eval\cand"
& $PY_COMFY -B "$SKILL\scripts\render.py" "$WORK\eval\ood_plan.json" "$WORK\eval\ood"
& $PY_VENV -B "$SKILL\scripts\eval_simple.py" sheet "$WORK\eval"
```

### 6.1 验收标准（固定 `0.8` 权重，须同时核对拼图与原尺寸 `cand/*.png`）
- **角色主体**：发色/挑染、瞳色与核心发型与对应 `Teacher` 稳定一致。
- **衣装大版型**：主轮廓、长度、层次与核心结构件无丢失，未被目标底模默认先验拉偏。
- **显著细节与不对称结构**：`Teacher` 稳定复现的特征细节与大面积不对称结构位置正确（源 LoRA 本身随种子浮动的随机属性与单图轻微局部误差豁免，不作为卡项）。
- **实景 OOD 与权重健康**：`$WORK\eval\ood_check.jpg` 背景光影自然解耦、无棚拍底色粘连或跨组串衣（存在 `Base / Appearance` 组时同步确认 `$WORK\eval\base_unseen_check.jpg` 零原衣回渗），且 `weights.py` 结果为 `[OK]`。

### 6.2 未达标分诊与迭代协议（单任务上限 3 轮）
1. **先查上游再动训练（严禁盲目全量重出母图）**：
   - **个别组版型漂移 / 局部部件缺失 / 不对称错位** → 对照该组母图拼图与 `curation.json`：检查全身图数量与组内一致性，仅对缺陷槽位执行 `plan_dataset.py --topup` + `render.py`，并核对 Layer 1 `extras` 是否缺少关键版型/子类锚定词或含冲突词；
   - **整体大版型准确但多组细部普遍发虚，且 `weights.py` 能量偏低** → 在确认母图干净的前提下提升训练轮数或复核冻结集后重训；
   - **`REF` 与 `Teacher` 自身即高度不一致** → 属源权重上限，停止无效迭代并向用户如实说明。
2. **授权与止损边界**：
   - 默认单轮验收未全通时，汇总具体缺陷、根因与最小返工方案等待用户确认；
   - 仅当用户明确要求“自主迭代到达标为止”时自动进入下一轮（`run2` / `run3`），达 **3 轮上限**（与 `train.py` 预算熔断一致）仍未全通即停止并汇报根因，绝不无限循环。

---

## Step 7: 可选导出成品包（需用户确认）

通用导出（适用于任意 ComfyUI / WebUI，先 dry-run 再 `--write`；若权重已被移动可附加 `--run "$WORK\run1"`）：

```powershell
& $PY_VENV -B "$SKILL\scripts\export_bundle.py" "$WEIGHT" "$($CFG.models_dir)\loras" --name "<CharName>_Anima.safetensors" --cover "$WORK\eval\ood\ood_g01.png"
& $PY_VENV -B "$SKILL\scripts\export_bundle.py" "$WEIGHT" "$($CFG.models_dir)\loras" --name "<CharName>_Anima.safetensors" --cover "$WORK\eval\ood\ood_g01.png" --write
```

若使用 SD Studio，另见可选集成脚本 `integrations/sd_studio_install.py`（需设置 `SD_STUDIO_CLIENT_DIR` 环境变量）。

---

## 附录：扩展模式操作要点

### A. 纯形象 / 自由换装模式（Identity-Only / `Appearance` 组）
- **适用**：源 LoRA 无固定服装（单触发词角色），或作者将 `Appearance` 与 `Outfit` 拆开且需保留换装自由度。
- **母图**：为该组准备 16–24 套互不重复的日常/风格服装写入 `requests.json` 的各行 `prompt`，特写/半身占比 60%–70%，避免锁死默认衣服。
- **打标反转**：`Layer 1` 只保留作者原触发词（及必要恒定外貌锚点），**绝不写服装**；每张母图实际穿的临时服装、颜色、鞋袜通过 `requests.json` 行级 `extra_tags` 或 `curation.json` 的 `row_extras` **详尽写入 `Layer 2 (.txt)`**。
- **步数与极简验收**：单组纯形象建议 `24 张 × 14–16 ep`；验收严格精简——`eval_simple.py` 会自动识别 `base_index`，跳过无意义空衣 `T | A`，仅渲染 **2 套固定未见跨风格服装 × 单种子**（女仆装 + 水手服，共 2 张）输出 `base_unseen_check.jpg`，确认脸型稳定且零原衣回渗（例如 `1 Base + 1 完整衣装` 整套验收仅需 `4 + 2 + 2 = 8` 张）。

### B. 自带独自画风的源 LoRA（动画截屏 / 强画风源权重）
按诉求三选一（涉及非 `0.8` 母图权重时，在 `requests.json` 顶层加 `"allow_custom_weight": true` 并在对应行设置 `"weight"`，`render.py` 与 `freeze_prodigy.py` 均原生支持）：
1. **双轨画风开关**：
   - 每组拆 50/50（推荐 `12 Track A + 12 Track B = 24 张/组`，2 组共 `48 张 × 12 ep = 576 steps`）：
     - **Track A（原画风轨）**：行级 `weight: 1.0`、**带原画风 tag（如 `anime screencap`）**、`artist_tag: ""`；`.txt` 保留画风 tag。
     - **Track B（多画师轨）**：行级 `weight: 0.85`、母图去掉原画风 tag 并叠加 24 画师池（默认 `0.8`，易双人画师降回 `0.65`）；通过行级 `omit_tags` 或 `curation.json` 的 `row_omit` 从 `.txt` 去掉画风 tag，末尾保留对应 `artist_tag`。
   - **极简验收上限**：在常规验收之外，**仅在 1 个代表组 × 1 个未见种子**上加测单行三联对比（1. 删 tag Anima 原画 / 2. 带 tag 原作画风 / 3. 删 tag + 1 个外部画风 LoRA `0.8`，共 **+3 张**），严禁做多画风 × 多衣装 × 多种子笛卡尔积。
   - **已知边界**：Pure DiT 自注意力层（`attn1`/`ff`）无文本开关，且强画风源 LoRA 在 Track B 仍会残留部分原作画风，因此关 tag 叠外部画风 LoRA 时虽可兼容但会有轻度拉平。
2. **强洗画风（追求 100% 不抢外部画风 LoRA）**：不混 Track A；出母图时将源 LoRA 降至 `0.6–0.7`（`allow_custom_weight: true`）并前置高权画师（或轮换叠加 ILL 画风 LoRA），**目视确认母图彻底脱掉原作画风后再训**。
3. **纯保留独自画风（不需叠外部画风 LoRA）**：全量按 Track A 原画风出母图，不加 24 画师池，`.txt` 不写画风剥离词，沿用 Pure DiT + Prodigy 即可。
