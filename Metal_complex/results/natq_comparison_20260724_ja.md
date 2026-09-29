# EGNN / EGNN-PFP vs u-NatQ / d-NatQ 比較 (2026-07-24)

[English](./natq_comparison_20260724.md)

対象: tmQMgデータセット、8物性。全手法を同一のtest set (n=7220) で評価した結果。

u-NatQ / d-NatQ は元の tmQMg データセット論文の Gilmer-MPNN 参照実装(u-NatQG / d-NatQG グラフ表現)を、
EGNN / EGNN-PFP と同一の split(`tmQMg/data/split_ids.json`: train 57,756 / val 7,220 / test 7,220)で
本研究側が再学習したモデル(2026-02〜03)。したがって NatQ の学習データと本比較の test set に重複はない。

元の評価パイプラインは非連結グラフ(対イオン等を含む分子)を評価対象から除外する仕様だったため
(test n=6964〜7069)、本比較では条件を揃えるべくその除外を行わず、test 7,220件全体で再評価している
(この再評価の際にモデルを再学習し直してはいない)。

入力の違い: EGNN-PFPはPFP記述子に加え、エッジ特徴としてtmQM由来のWiberg結合次数を使う。EGNN baselineはどちらも使わない。NatQはNBO由来のノード・エッジ特徴を使う。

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
- EGNN(Baseline、PFP記述子・結合次数なし)は多くの物性でu-NatQ/d-NatQにも劣る。

## 再現性

- u-NatQ/d-NatQ: 元論文の学習スクリプト(`tmQMg/scripts/Gilmer-MPNN/ml.py`)で、本研究と同一splitにより再学習したチェックポイント(各物性フォルダの `models/uNatQ_*.pt`, `models/dNatQ_*.pt`)。
- EGNN / EGNN-PFP: 各物性フォルダの `models/best_{baseline,pfp}_model.pth`。
- 再評価時はいずれのモデルも再学習せず、上記チェックポイントをそのまま使用。
- 評価スクリプト: `tmQMg/scripts/Gilmer-MPNN/{parse_graphs_once_v2.py, eval_one_v2.py}`(tmQMgリポジトリのローカルコピー内で実行。本リポジトリには含まず)
- 生の結果: [`natq_full_results_20260724.json`](./natq_full_results_20260724.json)
