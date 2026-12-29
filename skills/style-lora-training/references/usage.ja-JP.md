# 画風 LoRA の使い方

[English](usage.md) · [简体中文](usage.zh-CN.md) · [日本語](usage.ja-JP.md)

Python 3.10 以上の仮想環境で、スキルのディレクトリから実行します。originals、review、selected、run はリポジトリ外の作業先に置き換えます。利用許諾のある作品を使い、原画は変更しません。次の手順では学習は始まりません。

## 1. 作品一覧を作る

単体版では config.example.json を config.json にコピーしてパスを設定します。一括版は共有設定を利用できます。画像確認に GPU は不要です。

```sh
python -m pip install -r requirements.txt
python -B scripts/curate.py scan originals review
```

日付や差分がある場合はスキャンに `--metadata works.json` を追加します。[記入例](curation.md)に従い、原画からの相対パスをキーにして同一作品の差分には同じ work を指定します。同じ投稿内に独立作品が含まれる場合は原典を確認して区別します。日付が不明なら空文字列にします。文字領域の検出には `python -m pip install -r requirements-ocr.txt` を実行し、信頼できる PP-OCRv3 DB モデルを `--text-model detector.onnx` で指定します。

review/review.html を開きます。時期の異なる同じ題材と同時期の異なる題材を比較し、線、形、配色、陰影、質感の変化を確認します。媒体やスキャン品質の影響も考慮します。候補と不明点を提示し、対象時期、画風グループ、全体のいずれかを利用者が選ぶまで待ちます。指定済みならその範囲を使います。

## 2. 作品と差分を選ぶ

review/review.csv の action と reason に記入します。keep、exclude、holdout、crop から選びます。mask は依頼があり学習環境が対応している場合のみ使います。[座標の指定方法](curation.md)に従ってください。透かし、字幕、吹き出し、コマ枠を原寸で確認し、きれいな版や構図が完結するコマを優先します。線画や余白が意図的かどうかは目標の画風に照らして判断します。

少数の作品でも、表情、手の動き、衣装、光の局所的な違いに価値があれば残せます。同一作品で残す各行に distinct=yes と違いを記し、全差分を同じ側に入れます。再圧縮、サイズ、透かしだけの違いなら良質な一枚を選びます。類似ハッシュには見落としも誤検出もあります。前処理で --dupe-dist を安易に使わず、評価用には独立した作品を確保します。

```sh
python -B scripts/curate.py select review selected --confirmed-range 2020-01-01 2022-12-31
```

日付は利用者が選んだ期間に置き換えます。両端の日付を含み、日付不明の作品は除外します。全体を確認対象にする許可があれば日付指定の代わりに `--confirmed-all` を使い、対象外のグループを除外します。

## 3. タグを確認する

selected/train の最終画像と同名の UTF-8 テキストを確認します。トリガーを先頭に置き、タグはコンマで区切ります。切り抜き後は内容に合わせて付け直します。WD14 は任意です。selected/censor_review.csv の decision だけを編集します。

|入力|確定するタグ|
|---|---|
|mosaic|censored と mosaic censoring|
|bar|censored と bar censor|
|both|上記の三つ|
|generic|種類が不明な場合は censored のみ|
|none|上記三つの誤検出を取り消す|
|空欄|該当箇所も該当タグもない場合は変更しない|

ドット絵、圧縮ノイズ、模様と区別します。既存の該当タグは確認が必須です。モザイクを自動判別する機能はないため、漏れは手動で補います。遮蔽を確認した場合、確定版から重複と矛盾する uncensored を除きます。元のタグは変更しません。

## 4. データの確定と計画の確認

```sh
python -B scripts/audit_dataset.py selected/train --out review/audit.json
python -B scripts/freeze_dataset.py selected/train --out run --arch anima --no-shuffle
python -B scripts/selection.py run
python -B scripts/preflight.py --arch anima
python -B scripts/train.py run --arch anima --name style_trial
```

学習画像は最低 16 枚必要です。別に評価用の作品を確保します。run/dataset_meta.json の work_families と effective_images_by_family で作品数と反復を含む学習回数を確認し、偏りが強ければ差分を絞ります。画像やタグ、判定を変更したら再確定します。旧版で確認表がない場合は別のディレクトリに再選択します。

最後の二つのコマンドには学習環境の設定が必要です。[手順書](runbook.md)を参照してください。SDXL では sdxl に変更し --no-shuffle を外します。学習には別途許可が必要です。評価用の作品と比較して画風の再現性、異物の混入、画像の破綻を確認し、プロンプトへの追従性は別に記録します。
