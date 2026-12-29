Anima LoRA Skills 1.3.1 — 快速入门
English (README.txt) | 简体中文 (README.zh-CN.txt) | 日本語 (README.ja-JP.txt)

整理画风数据集或将角色 LoRA 迁移到 Anima。请先解压。

完整仓库从下方选择一条命令。目标可将 codex 替换为 antigravity 或 claude。单技能包直接解压至技能目录。
Windows PowerShell
  .\install.ps1 -Target codex -Mode copy
Linux / macOS
  bash install.sh --target codex --mode copy

使用 Python 3.10 以上的独立虚拟环境。在仓库或单技能目录执行下方命令。编辑生成的 config.json，单技能安装请复制 config.example.json 后填写。使用共享配置的复制安装需要保留仓库。
  python -m pip install -r requirements.txt

style-lora-training
由用户选定时期，检查文字、水印、差分和最终标注后冻结。用独立作品验收。
  skills/style-lora-training/references/usage.zh-CN.md

lora-cross-model-migration
先核对教师稳定性和服装定义，再准备数据。迁移训练预览使用 --plan-only。
  skills/lora-cross-model-migration/references/usage.zh-CN.md

不含模型或 GPU 环境。升级前备份私人配置。训练需另行授权。
