# キャラクター LoRA の移行

[English](usage.md) · [简体中文](usage.zh-CN.md) · [日本語](usage.ja-JP.md)

スキルのディレクトリで Python 3.10 以上の仮想環境を使います。単体版では config.example.json を config.json にコピーし、Python、対応する sd-scripts、WD14、ComfyUI、モデルのパスを設定します。GPU 関連パッケージと重みは別途用意します。

```sh
python -m pip install -r requirements.txt
python -B scripts/preflight.py
```

利用許諾、ベースモデル、トリガー、作者の作例、各グループの人物と衣装の特徴を記録します。目標が曖昧な場合や教師モデルの再現が安定しない場合は、データ作成を止めます。

[手順書](runbook.md)に沿って author.json を用意し、一括生成の前に教師モデルを確認します。複数のシードで基準と別のプロンプトを比較し、[採用基準](training-parameters.md)で判断します。タグを確認し、合格した画像のみを確定します。

RUN を確定済みのディレクトリに置き換え、計画と実行可否を確認します。グループ数だけでランクを決めないでください。

```sh
python -B scripts/train.py RUN --plan-only
```

学習には明示的な許可が必要です。同一のプロンプトとシードで比較してから新しい例でも確認し、衣装の構造の欠落をグループ単位で記録します。[評価記録](evidence.md)も参照してください。
