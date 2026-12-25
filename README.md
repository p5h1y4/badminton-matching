# バドミントン組合せの決め方

参加者24人、3コートのダブルス練習会で、実力が釣り合う組合せを1試合ごとに決めるアルゴリズムと、100日分のシミュレーションです。

決め方、数理モデル、結果は、発表ページ(`docs/index.html`)にまとめています。

## 動かし方

Python 3.9以降で動きます。追加のライブラリは不要です。

```sh
python3 simulate.py       # 100日分のシミュレーション
python3 robustness.py     # 乱数や抽選を変えた検証
python3 build_report.py   # 発表ページの作成
```

## 確かめ方

```sh
python3 -m unittest       # アルゴリズムのテスト
python3 verify.py         # 結果がルールどおりかを別の計算で検査
```

## ファイル

| ファイル | 内容 |
|---|---|
| `matching.py` | 組合せを決める本体 |
| `simulate.py` | 参加者の抽選と100日分の実行。ランク別の人数もここで設定 |
| `output/matches.csv` | 全3,000コートの組合せ |
| `output/violations.csv` | 均等でないコートの記録 |

選手名はすべてシミュレーション用の架空のものです。開発には生成AIのClaude(Anthropic)を使用しました。
