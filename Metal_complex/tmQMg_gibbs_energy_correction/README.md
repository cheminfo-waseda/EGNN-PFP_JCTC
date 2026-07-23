# tmQMg_gibbs_energy_correction

tmQMgデータセット（遷移金属錯体、DFT ORCA計算）を対象に、EGNN×PFPでGibbs自由エネルギー補正（ΔG）を予測します。

## アーキテクチャ

richdec構成（node_dec → pooling → graph_dec の2段デコーダ）、batch_size=96。
座標更新はOFF（EGNNLayerは特徴量のみ更新し、座標は入力のまま伝播）。

## 構成

```
tmQMg_gibbs_energy_correction/
├── scripts/
│   ├── 01_make_graph.py                       # グラフ構築（baseline用/pfp用）
│   ├── 02_train_egnn_pfp_richdec_bs96.py       # PFP記述子あり学習
│   └── 03_train_egnn_baseline_richdec_bs96.py  # baseline（PFP記述子なし）学習
└── models/
    ├── best_pfp_model.pth       # PFP記述子あり 学習済みモデル（epoch 500, Test MAE: 0.000701 Hartree）
    ├── best_baseline_model.pth  # baseline 学習済みモデル（epoch 500, Test MAE: 0.001014 Hartree）
    ├── uNatQ_gibbs_energy_correction.pt          # 参考: 元tmQMgデータセット論文のu-NatQGグラフ表現によるGilmer-MPNNモデル
    └── dNatQ_gibbs_energy_correction.pt          # 参考: 同d-NatQGグラフ表現によるGilmer-MPNNモデル
```

元データ・PFP記述子・学習済みグラフはサイズの都合上、本リポジトリには含めずローカルでのみ管理しています。
学習済みモデル（`models/`）は評価・推論の再現用に格納しています。
