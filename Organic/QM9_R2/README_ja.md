# QM9_R2

**対象物性:** 電子空間広がり ⟨R²⟩ (Bohr²) · **データセット:** QM9 · **モデル:** EGNN (baseline) vs EGNN-PFP

[English](./README.md)

## 結果(test MAE)

| モデル | MAE (Bohr²) |
|---|---:|
| EGNN (baseline) | 0.105 |
| EGNN-PFP | 0.168 |

出典: Uchiyama et al., arXiv:2602.03046, Table 3

> **注意**: ⟨R²⟩ はQM9の12物性のうち、PFP記述子の追加でMAEが**悪化する**唯一の物性です。PFP記述子は局所環境を表すのに対し、⟨R²⟩ は分子全体の空間的広がりを表す物性であることが一因と考えられます。

## スクリプト

以下の順に実行します(データ準備とパス設定は[トップのREADME](../../README_ja.md#再現手順)を参照)。

| スクリプト | 内容 |
|---|---|
| `scripts/1_import_data.py` | PyTorch Geometric経由でQM9を取得し、目的変数をコメント行に書いた `.xyz` を分子ごとに出力 |
| `scripts/2_build_graph.py` | baseline用・PFP用グラフ(`.pt`)の構築とランダム分割(seed 42) |
| `scripts/3_train_baseline.py` | PFP記述子なしのEGNNを学習 |
| `scripts/4_train_pfp.py` | EGNN-PFPを学習 |

## 学習設定(スクリプトの値)

- 最適化: Adam, 初期学習率 5e-4, cosine annealing, 1,000 epoch
- バッチサイズ: 96
- 全結合グラフ(距離カットオフなし)、座標更新なし
- 入力: baseline = 原子種one-hot H/C/N/O/F(5次元)、エッジ特徴なし / EGNN-PFP = ノード特徴261次元(PFP 256 + 原子番号 + 幾何特徴4)、エッジ特徴4次元
- 分割: ランダム、train : val : test = 100k : 18k : 13k の比率、seed 42
