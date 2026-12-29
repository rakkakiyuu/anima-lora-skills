Anima LoRA Skills 1.3.1 — Quick start
English (README.txt) | 简体中文 (README.zh-CN.txt) | 日本語 (README.ja-JP.txt)

Review a style dataset or migrate a character LoRA to Anima. Extract the archive before use.

From the full repository, choose one installer. Change codex to antigravity or claude if needed. Single-skill archives can be unpacked directly into your skills directory.
Windows PowerShell
  .\install.ps1 -Target codex -Mode copy
Linux / macOS
  bash install.sh --target codex --mode copy

Use Python 3.10+ in a virtual environment. Run the command below from the repository or a standalone skill. Edit the generated config.json or copy config.example.json for a standalone setup. Keep the repository available for copy installs using shared settings.
  python -m pip install -r requirements.txt

style-lora-training
Pick the period with the user. Review text, marks, variants and captions before freezing. Use independent works for evaluation.
  skills/style-lora-training/references/usage.md

lora-cross-model-migration
Check teacher consistency and outfit definitions before preparing the dataset. Use --plan-only to preview migration training.
  skills/lora-cross-model-migration/references/usage.md

No models or GPU runtime are bundled. Back up private settings before upgrading. Training requires separate approval.
