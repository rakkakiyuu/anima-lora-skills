Anima LoRA Skills 1.3.1 — クイックスタート
English (README.txt) | 简体中文 (README.zh-CN.txt) | 日本語 (README.ja-JP.txt)

画風データの整理とキャラクター LoRA の Anima への移行に対応します。先にアーカイブを展開してください。

一括版では次のどちらかを実行します。codex は antigravity または claude に変更できます。単体版はスキルのディレクトリに展開します。
Windows PowerShell
  .\install.ps1 -Target codex -Mode copy
Linux / macOS
  bash install.sh --target codex --mode copy

Python 3.10 以上の仮想環境で、リポジトリまたは単体版のディレクトリから次のコマンドを実行します。生成された config.json を編集してください。単体版では config.example.json をコピーして設定します。共有設定を参照するコピー版ではリポジトリを残してください。
  python -m pip install -r requirements.txt

style-lora-training
対象時期は利用者が選びます。文字、透かし、差分、タグを確認してからデータを確定し、別作品で評価します。
  skills/style-lora-training/references/usage.ja-JP.md

lora-cross-model-migration
教師モデルの再現性と衣装の定義を確認してからデータを準備します。移行の学習計画は --plan-only で確認できます。
  skills/lora-cross-model-migration/references/usage.ja-JP.md

モデルと GPU 環境は別途必要です。更新前に個人設定をバックアップしてください。学習には別途許可が必要です。
