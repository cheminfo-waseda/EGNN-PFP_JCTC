# EGNN / EGNN-PFP vs u-NatQ / d-NatQ 比較 (2026-07-24)

対象: tmQMgデータセット、8物性。全手法を同一のtest set (n=7220) で評価した結果。

u-NatQ / d-NatQ は元の tmQMg データセット論文自身の Gilmer-MPNN 参照実装・学習済みモデル。
元の評価パイプラインは非連結グラフ(対イオン等を含む分子)を評価対象から除外する仕様だったため、
本比較では EGNN / EGNN-PFP と条件を揃えるべく、その除外を行わず同一の72,196件(train 57,756 /
val 7,220 / test 7,220)で再評価している(モデルの再学習は行っていない)。

## 結果(全手法 n=7220)

| 物性 | 単位 | EGNN (Baseline) | EGNN-PFP | u-NatQ | d-NatQ | 最良 |
|---|---|---:|---:|---:|---:|---|
| HOMO | Hartree | 0.018504 | 0.003698 | **0.003217** | 0.003857 | u-NatQ |
| LUMO | Hartree | 0.018366 | 0.004099 | **0.003513** | 0.004397 | u-NatQ |
| HOMO-LUMO gap | Hartree | 0.009887 | **0.004345** | 0.006417 | 0.006863 | EGNN-PFP |
| Dipole | Debye | 0.7177 | **0.3394** | 0.9092 | 0.9132 | EGNN-PFP |
| Polarisability | Bohr³ | 5.2226 | **2.7387** | 5.1770 | 5.0360 | EGNN-PFP |
| Entropy | cal/mol/K | 1.5442 | **1.3226** | 1.9572 | 2.0568 | EGNN-PFP |
| Heat capacity | cal/mol/K | 0.4178 | **0.1879** | 0.2056 | 0.2160 | EGNN-PFP |
| Gibbs補正 | Hartree | 0.0010139 | **0.0007010** | 0.0010706 | 0.0012034 | EGNN-PFP |

太字/「最良」列が各行の最小(最良)MAE。

## 結論

- EGNN-PFPが8物性中6物性で最良(HOMO-LUMO gap, Dipole, Polarisability, Entropy, Heat capacity, Gibbs補正)。
- u-NatQがHOMO/LUMOの2物性で最良。
- EGNN(Baseline、PFP記述子なし)は多くの物性でu-NatQ/d-NatQにも劣り、PFP記述子の寄与の大きさを裏付ける。

## 再現性

- モデル重みは全て元論文(tmQMgデータセット論文, u-NatQ/d-NatQ)およびEGNN-PFP側の学習済みチェックポイントをそのまま使用(再学習なし)。
- 評価スクリプト: `tmQMg/scripts/Gilmer-MPNN/{parse_graphs_once_v2.py, eval_one_v2.py}`(元データセットリポジトリ側、本リポジトリには含まず)
- 生の結果: [`natq_full_results_20260724.json`](./natq_full_results_20260724.json)
