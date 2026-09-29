# Metal_complex（遷移金属錯体 / tmQMg）

[English](./README.md)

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
├── scripts/    # グラフ構築・baseline学習・PFP学習スクリプト（richdec構成, batch_size=96）
└── models/     # 学習済みモデル（best_pfp_model.pth / best_baseline_model.pth / uNatQ_*.pt / dNatQ_*.pt）
```

学習済みモデル（`models/`）は評価・推論の再現用に格納しています。元データ・PFP記述子(256次元, r2SCANモード)・結合次数・構築済みグラフは含めていません。[トップのREADME](../README_ja.md#再現手順)を参照してください。

スクリプト名の `richdec_bs96` は、2段readout(node decoder → pooling → graph decoder)とバッチサイズ96を表します。

## 結果（Baseline vs PFP, y-yプロット）

[`results/grid_8props_2x4_richdec_bs96.png`](./results/grid_8props_2x4_richdec_bs96.png)

8物性すべてでEGNN-PFPがEGNN(baseline)を上回る（詳細はtmQMg_xxx各READMEのTest MAEを参照）。

## 外部参照モデル(u-NatQ/d-NatQ)との比較

[`results/natq_comparison_20260724_ja.md`](./results/natq_comparison_20260724_ja.md)

元tmQMgデータセット論文のGilmer-MPNN参照実装(u-NatQ/d-NatQ)を、本研究と同一のsplit(`split_ids.json`)で再学習し、同一test set(n=7220)で比較。
EGNN-PFPが8物性中6物性(HOMO-LUMO gap, Dipole, Polarisability, Entropy, Heat capacity, Gibbs補正)で最良、
u-NatQがHOMO/LUMOの2物性で最良。
