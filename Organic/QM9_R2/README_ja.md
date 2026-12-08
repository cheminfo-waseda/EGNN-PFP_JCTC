# QM9_R2

**対象物性:** 電子空間広がり ⟨R²⟩ (Bohr²) · **データセット:** QM9 · **モデル:** EGNN (baseline) vs EGNN-PFP

[English](./README.md)

## 結果(test MAE)

| モデル | MAE (Bohr²) |
|---|---:|
| EGNN (baseline) | 0.0682 |
| EGNN-PFP | 0.164 |

test set（13,083分子）でのMAE。validation MAEが最小のモデルを使用。

> **注意**: ⟨R²⟩ はQM9の12物性のうち、PFP記述子の追加でMAEが**悪化する**唯一の物性です。PFP記述子は局所環境を表すのに対し、⟨R²⟩ は分子全体の空間的広がりを表す物性であることが一因と考えられます。

## スクリプト

以下の順に実行します(データ準備とパス設定は[トップのREADME](../../README_ja.md#再現手順)を参照)。

| スクリプト | 内容 |
|---|---|
| `scripts/1_import_data.py` | PyTorch Geometric経由でQM9を取得し、目的変数をコメント行に書いた `.xyz` を分子ごとに出力 |
| `scripts/2_build_graph.py` | baseline用・PFP用グラフ(`.pt`)の構築と仮のランダム分割(seed 42) |
| [`../splits/resplit_graphs.py`](../splits/resplit_graphs.py) | グラフを論文で使った Cormorant / EGNN の分割に振り分け直す（学習スクリプトが読む `*_official` のグラフ） |
| `scripts/3_train_baseline.py` | PFP記述子なしのEGNNを学習 |
| `scripts/4_train_pfp.py` | EGNN-PFPを学習 |

## 学習済みモデル

```
models/
├── best_pfp_model.pth        # EGNN-PFP チェックポイント
└── best_baseline_model.pth   # EGNN baseline チェックポイント
```

1,000 epochのうちvalidation MAEが最小のepochのチェックポイントです(baseline: epoch 970, EGNN-PFP: epoch 955。`epoch` キーに記録)。`.pth` は `model_state_dict`, `optimizer_state_dict`, `val_mae`, `history`、目的変数の正規化に使った `mean` と `mad`を持つdictで、モデルクラスは対応する学習スクリプト内で定義されています。これらのモデルのtest setの予測値は [`../results/predictions/`](../results/predictions) にあります。

## 学習設定(スクリプトの値)

- 最適化: Adam(β₁ = 0.9, β₂ = 0.999)、初期学習率 5e-4、weight decay 1e-16(実質なし)、cosine annealingで1,000 epochかけて1e-7まで。early stoppingなし、validation MAEが最小のepochのモデルを採用
- バッチサイズ: 96
- 全結合グラフ(距離カットオフなし)、座標更新なし、attentionあり、勾配クリッピング 1.0
- 目的変数の標準化: MAD標準化(trainの平均・MAD)
- 入力: baseline = 原子種one-hot H/C/N/O/F(5次元)、エッジ特徴なし / EGNN-PFP = ノード特徴261次元(PFP 256 + 原子番号 + 幾何特徴4)、エッジ特徴4次元
- 分割: Cormorant / EGNN の分割(Anderson et al. 2019。uncharacterized の 3,054 分子を除き seed 0)、train / val / test = 100,000 / 17,748 / 13,083分子。分子 ID は [`../splits/qm9_split.json`](../splits/qm9_split.json)
