# Metal_complex（遷移金属錯体 / tmQMg）

tmQMgデータセット（遷移金属錯体、DFT ORCA計算）を対象に、
EGNN×PFPによる物性予測を行います（JCTC投稿版: 旧tmQMから8物性・tmQMgに拡張）。

## 物性一覧（8物性）

| フォルダ | 物性 | 説明 |
|---|---|---|
| [`tmQMg_homo`](./tmQMg_homo) | ε_HOMO | HOMOエネルギー |
| [`tmQMg_lumo`](./tmQMg_lumo) | ε_LUMO | LUMOエネルギー |
| [`tmQMg_homo_lumo_gap`](./tmQMg_homo_lumo_gap) | Δε | HOMO-LUMOギャップ |
| [`tmQMg_dipole`](./tmQMg_dipole) | μ | 双極子モーメント |
| [`tmQMg_polarisability`](./tmQMg_polarisability) | α | 等方分極率 |
| [`tmQMg_entropy`](./tmQMg_entropy) | S | エントロピー |
| [`tmQMg_heat_capacity`](./tmQMg_heat_capacity) | Cv | 定積熱容量 |
| [`tmQMg_gibbs_energy_correction`](./tmQMg_gibbs_energy_correction) | ΔG | Gibbs自由エネルギー補正 |

各フォルダ構成は以下の通りです。

```
tmQMg_xxx/
├── README.md
└── scripts/    # グラフ構築・baseline学習・PFP学習スクリプト（richdec構成, batch_size=96）
```

元データ・PFP記述子・学習済みグラフ/チェックポイントはサイズの都合上、本リポジトリには含めずローカルでのみ管理しています。
