# 角色 LoRA 迁移

[English](usage.md) · [简体中文](usage.zh-CN.md) · [日本語](usage.ja-JP.md)

在技能目录内运行命令，使用 Python 3.10 或更新版本的虚拟环境。单独安装时将 config.example.json 复制为 config.json，配置解释器、兼容的 sd-scripts、WD14、ComfyUI 及模型路径。GPU 依赖与权重另备。

```sh
python -m pip install -r requirements.txt
python -B scripts/preflight.py
```

记录使用权限、底模、触发词、作者示例和每组身份、服装特征。目标无法定义或教师不稳定时，先停止制备。

按[运行手册](runbook.md)准备 author.json，批量渲染前先做教师快检。跨种子对照基准与变化提示词，按[准入标准](training-parameters.md)决定是否继续。复核标注，只冻结通过的样本。

把 RUN 换成冻结目录，预览计划并检查是否被阻止。组数不能单独决定秩。

```sh
python -B scripts/train.py RUN --plan-only
```

训练需另行授权。验收先用相同提示词和种子对照，再换新样例确认，逐组记录结构缺失。详见[证据说明](evidence.md)。
