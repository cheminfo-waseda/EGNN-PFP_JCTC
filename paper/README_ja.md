# Paper

[English](./README.md)

本リポジトリの手法・実験は以下の論文に基づきます。

**Impact of Local Descriptors Derived from Machine Learning Potentials in Graph Neural Networks for Molecular Property Prediction**

Ryoichi Uchiyama, Yuya Nakajima, Yuta Tanaka, Junji Seino

- Department of Chemistry and Biochemistry, School of Advanced Science and Engineering, Waseda University
- Waseda Research Institute for Science and Engineering, Waseda University
- AI Innovation Department, ENEOS Holdings, Inc.

PFP（Matlantisで取得したPreferred Potentialの原子embedding特徴量）をEGNN(E(n)-Equivariant Graph Neural Network)のノード特徴に組み込む"EGNN-PFP"モデルを提案し、QM9（有機分子12物性）およびtmQM（遷移金属錯体5物性）で、PFP記述子なしのEGNN baselineおよび既存3D GNN手法（SchNet, DimeNet++, PaiNN, ViSNetなど）と比較評価。

- QM9: 12物性中11物性でPFP記述子ありが上回る（例: 双極子モーメントMAE 0.029→0.022 D、HOMO-LUMOギャップ47.6→40.4 meV）
- tmQM: 5物性(μ, Δε, ε_HOMO, ε_LUMO, Metal_q)すべてでPFP記述子ありが大幅に上回る（例: Metal_q MAE 0.0562→0.0196）

**arXiv版と本リポジトリの違い**: arXiv版の遷移金属錯体の評価は **tmQM(5物性)** です。本リポジトリはJCTC投稿版で、**tmQMg(8物性)** に置き換え、u-NatQ / d-NatQ との比較を加えています。QM9(12物性)は、24モデルの学習条件を統一しました(batch 96、学習率 5×10⁻⁴、1,000 epoch、early stoppingなし)。熱化学量(ZPVE, U₀, U, H, G, C_v)とΔεのEGNN-PFPはこの条件で学習し直し、各物性フォルダのREADMEにはtest MAEを載せています。QM9 の分割は、すべて Cormorant / EGNN の分割(100,000 / 17,748 / 13,083。[`../Organic/splits/`](../Organic/splits))です。

`figures/make_parity_figures.py` は、[`../Metal_complex/results/predictions/`](../Metal_complex/results/predictions) の予測値から Figure 2(tmQMg のパリティプロット)を描きます。

**arXiv**: [arXiv:2602.03046](https://arxiv.org/abs/2602.03046)(*J. Chem. Theory Comput.* 投稿中)
