# Style LoRA Training

[English](references/usage.md) · [简体中文](references/usage.zh-CN.md) · [日本語](references/usage.ja-JP.md)

[Source review](references/curation.md) · [Runbook](references/runbook.md) · [Agent instructions](SKILL.md)

Run commands from this folder with Python 3.10+. For a standalone install copy config.example.json to config.json and edit local paths. Keep data and outputs outside the public repository.

```sh
python -m pip install -r requirements.txt
python -B scripts/curate.py scan originals review
```

Inspect review.html. Agree on the target period or visual group with the user, review each relevant row and follow the [selection and freeze steps](references/curation.md). The optional CPU text detector needs requirements-ocr.txt and a trusted local DB model. Review, tagging and training are separate stages.

For training install compatible sd-scripts, PyTorch, accelerate, transformers, diffusers, safetensors and bitsandbytes or Anima Prodigy in the configured interpreter. Use ComfyUI and compatible checkpoints for rendering. Check the selected architecture with `python -B scripts/preflight.py --arch anima` or `--arch sdxl`. Check GPU compatibility separately. Plan first and obtain explicit approval before execution.

[MIT License](LICENSE)
