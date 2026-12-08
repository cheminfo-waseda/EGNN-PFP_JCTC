# Organic（有機分子 / QM9）

[English](./README.md)

QM9データセット（有機小分子、約13万分子、B3LYP/6-31G(2df,p)レベル）を対象に、
EGNN×PFPによる物性予測を行います。

## 物性一覧（12物性）

| フォルダ | 物性 | 説明 | EGNN | EGNN-PFP |
|---|---|---|---:|---:|
| [`QM9_dipole`](./QM9_dipole) | μ | 双極子モーメント | 0.0275 | **0.0235** |
| [`QM9_polarizability`](./QM9_polarizability) | α | 等方分極率 | 0.0696 | **0.0647** |
| [`QM9_HOMO`](./QM9_HOMO) | HOMO | HOMOエネルギー | 28.4 | **22.9** |
| [`QM9_LUMO`](./QM9_LUMO) | LUMO | LUMOエネルギー | 23.0 | **21.6** |
| [`QM9_HOMO_LUMO_gap`](./QM9_HOMO_LUMO_gap) | gap | HOMO-LUMOギャップ | 47.5 | **38.4** |
| [`QM9_R2`](./QM9_R2) | ⟨R²⟩ | 電子空間広がり | **0.0682** | 0.164 |
| [`QM9_ZPVE`](./QM9_ZPVE) | ZPVE | 零点振動エネルギー | 1.68 | **1.37** |
| [`QM9_U0`](./QM9_U0) | U₀ | 内部エネルギー(0K) | 11.3 | **9.41** |
| [`QM9_U`](./QM9_U) | U | 内部エネルギー(298.15K) | 11.8 | **9.30** |
| [`QM9_H`](./QM9_H) | H | エンタルピー | 11.7 | **9.62** |
| [`QM9_G`](./QM9_G) | G | 自由エネルギー | 11.4 | **10.6** |
| [`QM9_Cv`](./QM9_Cv) | Cv | 定積熱容量 | 0.0335 | **0.0269** |

数値はtest MAE(13,083分子、validation MAEが最小のモデル)。単位はμ: D、α: Bohr³、⟨R²⟩: Bohr²、Cv: cal/mol·K、それ以外はmeV。全モデル batch 96、学習率 5×10⁻⁴、1,000 epoch(early stoppingなし)。

各フォルダ構成は以下の通りです。

```
QM9_xxx/
├── README.md / README_ja.md   # 物性・結果・スクリプト・設定
└── scripts/
    ├── 1_import_data.py     # QM9 → 分子ごとの .xyz
    ├── 2_build_graph.py     # baseline用・PFP用グラフ(仮のランダム分割、seed 42)
    ├── 3_train_baseline.py  # PFP記述子なしのEGNN
    └── 4_train_pfp.py       # EGNN-PFP
└── models/
    ├── best_pfp_model.pth       # EGNN-PFP チェックポイント
    └── best_baseline_model.pth  # EGNN baseline チェックポイント
```

分割は [`splits/`](./splits)、24 モデルの test set の予測値と指標は [`results/`](./results) にあります。

一部のフォルダには作図・評価用スクリプト(`5_*.py`, `6_*.py`)もあります。元データ・PFP記述子(256次元, ωB97XDモード)・グラフは含めていません。[トップのREADME](../README_ja.md#再現手順)を参照してください。
