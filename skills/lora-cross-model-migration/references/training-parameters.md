# 人物迁移的造型准入与选参

只迁移有明确造型依据的人物。先确定要还原哪套衣服，再测教师，最后选参。

## 先核对目标

- 逐组从作者明确的服装标签、作者对应版本的参考图或用户明确指定的参考中，写出主版型、配色和可辨认细节。记录出处，原始触发词保持不变。单触发词有明确参考也可以纳入。
- 没有指定造型、仅能确认身份、作者示例彼此冲突且无法确定目标，均判准入不合格。不得临时指定换装、按生成频率猜默认衣服、删掉失败组或把生成图当原始依据。若含独立 Base 组，不自动改写成衣装组。
- 在 author.json 保留原作者字段，base_index 为 null。制图前添加 outfit_targets，按展开后的训练组顺序从 1 编号。source 仅允许 author_tags、author_reference、user_reference。reference 填具体出处或文件位置。

## 再核对教师

出图前固定必验项、视角、提示词、负向、底模、采样参数及至少两个种子。无画师，正面全身，必要时补背面或侧面。默认验收权重 0.8，母图权重单独记录。身份、指定服装版型、配色、关键件、无串衣都要过。每组都测指定造型本身，换场景不换衣服。任一失败或无法核实均不放行。不得用好图抵消失败，或事后换种子救分。

小样核实后添加 transfer_review。evidence 指向原图及逐项记录，数组按 seeds 顺序，仅逐图人工核实通过才填 true。下例是需合并到 author.json 的字段，故意保留一个失败，必须拒绝。

```json
{
  "base_index": null,
  "outfit_targets": {
    "1": {"source":"author_reference","reference":"design-v2.png","structure":"短款双排扣外套","colors":"藏蓝白边","details":"左胸银色徽章"}
  },
  "transfer_review": {
    "evidence":"review/teacher.json", "seeds":[11,12],
    "groups":{"1":{"default":[true,false]}}
  }
}
```

运行 `python -B scripts/training_plan.py author.json --check-teacher`。程序检查人工记录及覆盖，不自动看图，不验证引用内容。未通过不得批量制图、冻结或开训。旧多组缺记录只允许预览。

## 统一起点与动态选点

默认仅适用于本技能的 Anima Pure DiT + Prodigy、等额冻结、batch 1、累积 1、重复 1。先用 train.py RUN --plan-only 或 train.ps1 -Run RUN -PlanOnly。blocked 为真不训练。批准训练前报告实际组数、每组图数、总步数、检查点预算和外推范围。

- 从 Dim 32、Alpha 16 起步。cosine 总计划固定 20 轮，每 4 轮保存。第 e 轮步数 = 组数 × 每组图片数 × e。组数影响总步数，不在第六组强制升秩。每组少于 12 张先核对覆盖，若有依据仍要使用，显式指定计划轮数。12 是数据复核提示线，不是质量结论。
- 选中第 8 轮时记录为 8/20，不能把 max_train_epochs 改成 8 来复现。手动指定总轮数会改变学习率轨迹。默认训练器不会自动暂停、看图或杀进程。无法边训边评时先跑完再选点，不能把理论节省算成实际节省。
- 依据为一个角色每组 16 张的 5/6 组对照，Rank32 与 48 各跑 20 轮。5 组优先 32 的 16/20（1280 步）。6 组优先 32 的 8/20（768 步），与 48 的 20/20 综合同分，后者固定造型高 3 分、陌生场景低 3 分。仅四个候选完成全套复核，设备跨组不同，评分为人工估分。该证据支持取消强制升档。任何新角色都须验收，其他规模均属外推。extrapolated 仅标记组数、配额、秩和计划是否超出试验组合。
- 单套失误先排查母图、左右、取景、标注和触发词。多组在多个检查点反复混衣，且上述原因已排除，才考虑同数据、同计划、同种子的 Dim 48 / Alpha 24 对照。后期回退时保留已合格的较早检查点。最多三次训练，重训须符合用户授权。教师不稳定立即停止。

## 交付判定

1. 预先固定每组造型必验项及场景。筛查可以抽样，但进入交付判断要覆盖全部组的正面及至少一组陌生场景。高风险组均加入陌生场景。先执行 weights.py RUN 生成 weights.json。检查权重有限性、架构及实际可加载性。能量、损失、总分只用于诊断，不能抵消某一必验项失败。
2. 筛查和复核均使用 eval_simple.py plan RUN WEIGHT DIR --confirm --seeds 920301,920302 生成含双种子 OOD 的计划。复核另换目录和两个未用于训练、教师检查、任何选参或先前复核的种子。沿用相同场景、提示词和 0.8 强度，分别渲染教师、候选和 OOD。逐图与教师及独立参考对照，人工判每项。遮挡补证，源失败停止，禁止删除失败行。
3. 每阶段各填一份下述 JSON。组号用从 1 起的字符串，default 对应 cand/g01_s1.png，ood 对应 ood/ood_g01_s1.png。只写当前候选的图，保留同名渲染 JSON。每组每场景每种子一行。identity 为身份，structure 为版型，colors 为配色，details 为全部指定细节，integrity 为完整且无串衣。允许追加预先指定的逐件检查。值为 pass、fail、unknown、occluded。以下仅为首行示意，缺行会拒绝。

```json
{
  "seeds":[920301,920302],
  "required":{"1":{
    "default":["identity","structure","colors","details","integrity"],
    "ood":["identity","structure","colors","details","integrity"]
  }},
  "candidates":{"model":[
    {"group":"1","case":"default","seed":920301,"image":"cand/g01_s1.png",
     "checks":{"identity":"pass","structure":"pass","colors":"pass","details":"fail","integrity":"pass"}}
  ]}
}
```

4. 运行下列命令。程序检查声明的判读及文件关联，不自动判图。人工另核对教师、提示词、实际造型、所有历史种子及授权。退出 2 表示证据有误，退出 0 仅表示完成判定，必须读取 action。

```sh
python -B scripts/checkpoint_review.py RUN WEIGHT screen.json
python -B scripts/checkpoint_review.py RUN WEIGHT screen.json confirm.json
```

| action | 决策 |
|---|---|
| review_next | 本点不合格，先查原因，无源或数据问题时看同计划下一点 |
| confirm | 初筛全过，换未见种子独立复核 |
| diagnose | 到末轮仍失败或独立复核失败，停止交付并定位根因 |
| deliver | 两阶段必验项均通过，人工确认上述条件后可交付，不自动入库 |

同等合格优先较小权重与较早检查点。报告权重 SHA256、Dim/Alpha、选中轮次/计划轮次、实际训练步数、分组缺陷、复核证据与未测范围。若用复核结果再选参，下一次必须换新的留出种子。

## Opt-in review during training

Use one trainer and one reviewer per run. Only enable this with a compatible sd-scripts save hook and separate inference capacity. The process waits indefinitely after each intermediate save, keeping optimizer state, schedule and VRAM. Do not start a second trainer in the same directory.

```sh
python -B scripts/review_pause.py RUN
python -B scripts/checkpoint_review.py RUN WEIGHT screen.json --signal
python -B scripts/checkpoint_review.py RUN WEIGHT screen.json confirm.json --signal
```

Use the pending file from RUN/weights. Follow the evidence rules above. Send the second command with confirmation data only when screening returned `confirm`. That result leaves the trainer waiting. A matching ticket, digest and epoch bind the answer. `review_next` continues the original schedule. `deliver` and `diagnose` exit after the intermediate save. Use `python -B scripts/review_pause.py RUN --stop` to abandon a pending run. Exit code zero alone never certifies delivery. No final alias or resumable optimizer snapshot is promised on early exit. Review the last epoch offline without --signal. This experimental hook needs a live smoke test on each trainer version.
