# tmQMg_gibbs_energy_correction

**対象物性:** Gibbs自由エネルギー補正 ΔG_corr (Hartree; tmQMgの列 `gibbs_energy_correction`) · **データセット:** tmQMg · **モデル:** EGNN (baseline) vs EGNN-PFP

[English](./README.md)

## 結果(test MAE, n = 7,220)

| モデル | MAE (Hartree) |
|---|---:|
| EGNN (baseline) | 0.0010139 |
| EGNN-PFP | **0.0007010** |
| u-NatQ (Gilmer-MPNN, 参照) | 0.0010706 |
| d-NatQ (Gilmer-MPNN, 参照) | 0.0012034 |

4モデルとも同一のsplitで学習・評価しています。詳細: [`../results/natq_comparison_20260724_ja.md`](../results/natq_comparison_20260724_ja.md)

## 構成

```
tmQMg_gibbs_energy_correction/
├── scripts/
│   ├── 01_make_graph.py                        # split_ids.json に従い baseline用・PFP用グラフ(.pt)を構築
│   ├── 02_train_egnn_pfp_richdec_bs96.py       # EGNN-PFPの学習
│   └── 03_train_egnn_baseline_richdec_bs96.py  # EGNN baseline(PFP記述子なし)の学習
└── models/
    ├── best_pfp_model.pth         # EGNN-PFP チェックポイント
    ├── best_baseline_model.pth    # EGNN baseline チェックポイント
    ├── uNatQ_gibbs_energy_correction.pt   # 参照: u-NatQGグラフ上のGilmer-MPNN (state_dict)
    └── dNatQ_gibbs_energy_correction.pt   # 参照: d-NatQGグラフ上のGilmer-MPNN (state_dict)
```

EGNNのチェックポイントは500 epochのうちvalidation MAEが最小のepochのものです(baseline: epoch 491, EGNN-PFP: epoch 323。`epoch` キーに記録)。`.pth` は `model_state_dict`, `optimizer_state_dict`, `val_mae`, `history`, `model_type` を持つdictで、モデルクラスは対応する学習スクリプト内で定義されています。NatQのチェックポイントは [uiocompcat/tmQMg](https://github.com/uiocompcat/tmQMg) のGilmer-MPNN実装(`scripts/Gilmer-MPNN/nets.py`)用の `state_dict` です。

## 設定(スクリプトの値)

- EGNN: 7層, 隠れ次元128, 座標更新なし, 距離カットオフ 5.0 Å
- 2段readout: node decoder → mean pooling → graph decoder
- ノード特徴: baseline 5次元 / EGNN-PFP 261次元(PFP記述子256次元 + 5)
- エッジ特徴: baseline 1次元(距離) / EGNN-PFP 5次元(距離, PFPコサイン類似度, PFP距離, 距離×類似度, tmQM由来のWiberg結合次数)
- Adam (lr 5e-4), cosine annealingで1e-7まで, 500 epoch, バッチサイズ96
- 分割: `split_ids.json`(金属中心で層化, 80/10/10, seed 42)
