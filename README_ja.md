# EGNN-PFP: 機械学習ポテンシャル由来の記述子による分子物性予測

[English](./README.md)

本リポジトリは **EGNN-PFP** のコードと学習済みモデルをまとめたものです。EGNN-PFPは、E(n)同変グラフニューラルネットワーク(EGNN)の原子特徴に、汎用ニューラルネットワークポテンシャル **PFP**(Preferred Potential、[Matlantis](https://matlantis.com/)で利用可能)から取り出した256次元の原子記述子を加えたモデルです。

> R. Uchiyama, Y. Nakajima, Y. Tanaka, J. Seino, *Impact of Local Descriptors Derived from Machine Learning Potentials in Graph Neural Networks for Molecular Property Prediction*, [arXiv:2602.03046](https://arxiv.org/abs/2602.03046)(*J. Chem. Theory Comput.* 投稿中)

arXiv版からの変更点は、遷移金属錯体のベンチマークを **tmQM(5物性)** から **tmQMg(8物性)** に置き換えたことと、tmQMg論文の参照モデル u-NatQ / d-NatQ との比較を加えたことです。QM9は24モデルすべてを統一した条件(batch 96、学習率 5×10⁻⁴、early stoppingなしの1,000 epoch)で学習し直し(分割は Cormorant / EGNN の 100,000 / 17,748 / 13,083)、test setのMAEを示しています。

## 構成

| ディレクトリ | 対象 | データセット | 内容 |
|---|---|---|---|
| [`Organic/`](./Organic) | 有機小分子 | QM9, 12物性 | スクリプト, 学習済みモデル, 分割, test setの予測値 |
| [`Metal_complex/`](./Metal_complex) | 遷移金属錯体 | tmQMg, 8物性 | スクリプト, 学習済みモデル, 分割, test setの予測値, 比較結果 |
| [`paper/`](./paper) | — | — | 論文情報, Figure 2 の作図スクリプト |

物性ごとにフォルダがあり(例: `Organic/QM9_HOMO/`, `Metal_complex/tmQMg_homo/`)、各READMEにスクリプト・設定・結果を記載しています。元データ・PFP記述子・構築済みグラフは含めていません([データ](#2-データ)を参照)。

## 手法の概要

分子ごとに3次元構造からグラフを作り、EGNNに入力します。各フォルダで比較する2つのモデルの違いは入力特徴だけです。

| | ノード特徴 | エッジ特徴 |
|---|---|---|
| **EGNN (baseline), QM9** | 原子種one-hot H/C/N/O/F(5次元、元のEGNNと同じ) | なし(メッセージ関数内で距離の2乗のみ使用) |
| **EGNN (baseline), tmQMg** | 原子番号 + 幾何特徴4つ(5次元) | 距離(1次元) |
| **EGNN-PFP** | PFP記述子256次元 + 原子番号 + 幾何特徴4つ(261次元) | 距離, 2原子のPFP記述子のコサイン類似度とユークリッド距離, 距離×類似度(4次元)。tmQMgではさらにtmQM由来のWiberg結合次数を加えた5次元 |

コード上の幾何特徴4つは、分子の幾何中心からの距離、最近接原子との距離、他の全原子との平均距離、3.0 Å以内の原子数です。

- 全モデルで**座標更新はしていません**(原子座標は入力のまま)。
- QM9: EGNN 7層, 隠れ次元128, sum pooling, batch 96, 学習率 5×10⁻⁴, 1,000 epoch(early stoppingなし、validation MAEが最小のepochのモデルを採用)。分子サイズとともに増える物性(α, ⟨R²⟩, ZPVE, U₀, U, H, G, C_v)はMAD標準化し、μ, ε_HOMO, ε_LUMO, Δε は標準化なし
- tmQMg: EGNN 7層, 隠れ次元128, 2段readout(node decoder → pooling → graph decoder。μとαはsum pooling、他はmean pooling)、バッチサイズ96, 500 epoch

物性ごとの詳細は各フォルダのREADMEを参照してください。

## 結果

### tmQMg(test set, n = 7,220, MAE)

| 物性 | 単位 | EGNN | EGNN-PFP | u-NatQ | d-NatQ |
|---|---|---:|---:|---:|---:|
| ε_HOMO | Hartree | 0.018504 | 0.003698 | **0.003217** | 0.003857 |
| ε_LUMO | Hartree | 0.018366 | 0.004099 | **0.003513** | 0.004397 |
| Δε(HOMO-LUMOギャップ) | Hartree | 0.009887 | **0.004345** | 0.006417 | 0.006863 |
| μ | Debye | 0.7177 | **0.3394** | 0.9092 | 0.9132 |
| α | Bohr³ | 5.2226 | **2.7387** | 5.1770 | 5.0360 |
| S | cal/mol/K | 1.5442 | **1.3226** | 1.9572 | 2.0568 |
| C_v | cal/mol/K | 0.4178 | **0.1879** | 0.2056 | 0.2160 |
| Gibbs補正 ΔG | Hartree | 0.0010139 | **0.0007010** | 0.0010706 | 0.0012034 |

u-NatQ / d-NatQ は tmQMg論文([Kneiding et al., *Digital Discovery* 2023](https://doi.org/10.1039/D2DD00129B))のGilmer-MPNNモデルです。元のコードを使い、EGNN / EGNN-PFPと**同一のtrain/validation/test split**で本研究側が再学習しました。詳細は [`Metal_complex/results/natq_comparison_20260724.md`](./Metal_complex/results/natq_comparison_20260724.md) を参照してください。

### QM9(test MAE, n = 13,083)

| 物性 | 単位 | EGNN | EGNN-PFP |
|---|---|---:|---:|
| μ | D | 0.0275 | **0.0235** |
| α | Bohr³ | 0.0696 | **0.0647** |
| ε_HOMO | meV | 28.4 | **22.9** |
| ε_LUMO | meV | 23.0 | **21.6** |
| Δε | meV | 47.5 | **38.4** |
| ⟨R²⟩ | Bohr² | **0.0682** | 0.164 |
| ZPVE | meV | 1.68 | **1.37** |
| U₀ | meV | 11.3 | **9.41** |
| U | meV | 11.8 | **9.30** |
| H | meV | 11.7 | **9.62** |
| G | meV | 11.4 | **10.6** |
| C_v | cal/mol·K | 0.0335 | **0.0269** |

## 再現手順

### 1. 環境

実行時の環境は以下の通りで、[`requirements_qm9.txt`](./requirements_qm9.txt) と [`requirements_tmqmg.txt`](./requirements_tmqmg.txt) に書いてあります。QM9 と tmQMg で版が違う(例: PyTorch 2.0.1 / 2.3.1、NumPy 1.26 / 2.2)ので、環境は分けてください。

```bash
pip install -r requirements_qm9.txt     # Organic/(QM9)
pip install -r requirements_tmqmg.txt   # Metal_complex/(tmQMg)
```

| パッケージ | QM9 | tmQMg |
|---|---|---|
| Python | 3.10.18 | 3.10.20 |
| PyTorch | 2.0.1 (CUDA 11.7) | 2.3.1 (CUDA 12.1) |
| PyTorch Geometric | 2.6.1 | 2.8.0 |
| torch-scatter | 2.1.2 | 2.1.2 |
| NumPy | 1.26.4 | 2.2.6 |
| pandas / scikit-learn | 2.3.3 / 1.7.2 | 2.3.3 / 1.7.2 |
| matplotlib / tqdm | 3.10.6 / 4.67.1 | 3.10.9 / 4.68.4 |

GPU: NVIDIA Tesla V100(16/32 GB)および GeForce RTX 4080 SUPER

### 2. データ

| データ | 入手先 | 使用箇所 |
|---|---|---|
| QM9 | `1_import_data.py` 内の `torch_geometric.datasets.QM9` が自動でダウンロード | `Organic/` |
| QM9の分割([`Organic/splits/qm9_split.json`](./Organic/splits/qm9_split.json)) | Cormorant(Anderson et al. 2019)/ EGNN(Satorras et al. 2021)の分割。uncharacterized の 3,054 分子を除き、`np.random.seed(0)` の並べ替えで 100,000 / 17,748 / 13,083。`make_qm9_split.py` で作成し、Cormorant の `gen_splits_gdb9()` と分子単位で一致を確認 | `Organic/` |
| tmQMgの構造と物性値(`xyz/`, `tmQMg_properties_and_targets.csv`) | [uiocompcat/tmQMg](https://github.com/uiocompcat/tmQMg) | `Metal_complex/` |
| tmQMgのsplit(`split_ids.json`) | tmQMgのCSVから作成。tmQMgの `scripts/outliers.txt` にある外れ値2,390件を除外し、金属中心で層化した80/10/10分割(seed 42)→ 57,756 / 7,220 / 7,220 | `Metal_complex/` |
| Wiberg結合次数(`tmQM_X*.BO.gz`) | [uiocompcat/tmQM](https://github.com/uiocompcat/tmQM) | `Metal_complex/`(EGNN-PFPのみ) |
| PFP記述子 | Matlantisで計算(PFP v8。QM9はωB97XDモード、金属錯体はr2SCANモード)。Matlantisのライセンスが必要で、再配布はできません。`.xyz` のファイル名をキー、`(原子数, 256)` の配列を値とする `.npz` 形式 | 両方(EGNN-PFPのみ) |

### 3. パスと補助モジュール

スクリプト中のデータのパス(`TMQMG_DATA_DIR`, `DESCRIPTOR_B3LYP_PATH`, `PFP_DESCRIPTOR_PATHS`, `BOND_ORDER_FILE`, グラフと出力先など)は、環境変数 `EGNN_PFP_DATA_DIR` で指定するデータ用ディレクトリからの相対パスです。指定しない場合は、リポジトリ直下の `data/` を使います。

```bash
export EGNN_PFP_DATA_DIR=/path/to/your/data
```

その下の構成は研究室のクラスタでの配置(例: `QM9_G/graphs_G_qm9_B3LYP_pfp_official`、`tmQMg/...`)のままです。データをこの構成で置くか、各スクリプト冒頭のパスを書き換えてください。

グラフ構築スクリプトは、補助モジュール [`common/build_graph_utils.py`](./common/build_graph_utils.py)(`BASE_DIR` 経由で `sys.path` に追加)から `build_node_features`, `build_edges`, `build_edges_fully_connected` を読み込みます。これらは[手法の概要](#手法の概要)にあるノード・エッジ特徴を計算する関数です。

### 4. 実行

物性フォルダごとに、番号順にスクリプトを実行します。

- **QM9**(`Organic/QM9_*/scripts/`): `1_import_data.py` → `2_build_graph.py` → `Organic/splits/resplit_graphs.py`(Cormorant / EGNN の分割) → `3_train_baseline.py` → `4_train_pfp.py`(→ 作図・評価スクリプトがあれば実行)
- **tmQMg**(`Metal_complex/tmQMg_*/scripts/`): `01_make_graph.py` → `02_train_egnn_pfp_richdec_bs96.py` / `03_train_egnn_baseline_richdec_bs96.py`

GPU 1枚で実行できます。チェックポイント、学習履歴、parity plotはスクリプトで指定した出力先に保存されます。

### 5. 学習済みモデルの利用

```python
import torch
ckpt = torch.load("Metal_complex/tmQMg_homo/models/best_pfp_model.pth", map_location="cpu", weights_only=False)
# キー: epoch, model_state_dict, optimizer_state_dict, train_loss, train_mae, val_mae, history, model_type
# 対応する学習スクリプト内のクラスでモデルを作ってから読み込む。例:
#   model = EGNN_PFP_HOMO(input_dim=261, hidden_dim=128, edge_dim=5, num_layers=7)
#   model.load_state_dict(ckpt["model_state_dict"])
```

QM9(`Organic/QM9_*/models/`)の24モデルのチェックポイントには、MAD正規化で学習した物性について `mean` と `mad` も入っています。

```python
ckpt = torch.load("Organic/QM9_HOMO/models/best_pfp_model.pth", map_location="cpu", weights_only=False)
# キー: epoch, model_state_dict, optimizer_state_dict, train_loss, train_mae, val_mae, history(+ mean, mad)
#   model = EGNN_Official(in_node_nf=261, in_edge_nf=4, hidden_nf=128, n_layers=7, attention=True, node_attr=True)
#   (baseline は in_node_nf=5。3_train_baseline.py / 4_train_pfp.py を参照)
```

## 引用

本コードを利用する場合は論文を引用してください([`CITATION.cff`](./CITATION.cff) も参照)。

```bibtex
@article{uchiyama2026egnnpfp,
  title   = {Impact of Local Descriptors Derived from Machine Learning Potentials in Graph Neural Networks for Molecular Property Prediction},
  author  = {Uchiyama, Ryoichi and Nakajima, Yuya and Tanaka, Yuta and Seino, Junji},
  journal = {arXiv preprint arXiv:2602.03046},
  year    = {2026}
}
```

使用したデータセットの論文もあわせて引用してください: QM9(Ramakrishnan et al., *Sci. Data* 2014)、tmQM(Balcells & Skjelstad, *J. Chem. Inf. Model.* 2020)、tmQMg(Kneiding et al., *Digital Discovery* 2023)。

## ライセンス

本リポジトリのコードは [MIT License](./LICENSE) で公開します。u-NatQ / d-NatQ のチェックポイントは [uiocompcat/tmQMg](https://github.com/uiocompcat/tmQMg) のGilmer-MPNNコード(MIT License, © 2024 Hannes Kneiding)で学習したものです。PFPとMatlantisは株式会社Preferred Computational Chemistryの製品で、PFP記述子は本リポジトリでは配布していません。
