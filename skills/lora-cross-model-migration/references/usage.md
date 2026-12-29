# Character LoRA migration

[English](usage.md) · [简体中文](usage.zh-CN.md) · [日本語](usage.ja-JP.md)

Run commands from the skill folder. Use a virtual environment with Python 3.10+. Copy config.example.json to config.json for standalone use. Set the local Python runtimes, compatible sd-scripts checkout, WD14 files, ComfyUI and model paths. GPU packages and weights are separate.

```sh
python -m pip install -r requirements.txt
python -B scripts/preflight.py
```

Record source permissions, checkpoint, trigger, author examples and the expected identity and outfit features for each group. If the target is ambiguous or inconsistent, stop before creating training data.

Follow the [runbook](runbook.md) to prepare author.json and probe the teacher before a full render. Review reference and alternate prompts across seeds. Use the [admission criteria](training-parameters.md) to decide whether to proceed. Review captions and freeze only accepted samples.

Replace RUN with the frozen run directory. Preview the schedule and check for a blocked plan. Group count alone does not determine rank.

```sh
python -B scripts/train.py RUN --plan-only
```

Get explicit permission before training. Compare matching prompts and seeds, then verify on fresh examples. Record structure failures by group. See the [evidence guide](evidence.md).
