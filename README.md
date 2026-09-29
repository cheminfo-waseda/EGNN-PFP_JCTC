# EGNN-PFP (JCTC version)

PFP（Matlantis社の汎用ニューラルポテンシャル"Preferred Potential"）が学習した原子embedding（記述子）を、
E(n)-Equivariant Graph Neural Network(EGNN)の入力特徴として活用し、量子化学計算で得られる各種物性値を
高速かつ高精度に予測するプロジェクトです。

本リポジトリはJCTC投稿向けバージョンで、公開版 [`Ryoichi-lab/EGNN-PFP`](https://github.com/Ryoichi-lab/EGNN-PFP) に対し
Metal_complexをtmQM(5物性)からtmQMg(8物性)に拡張しています。Organic(QM9)側は変更ありません。

## 構成

| ディレクトリ | 対象 | データセット |
|---|---|---|
| [`Organic/`](./Organic) | 有機分子 | QM9（12物性） |
| [`Metal_complex/`](./Metal_complex) | 遷移金属錯体 | tmQMg（8物性） |
| [`paper/`](./paper) | 参考論文 | — |

各物性フォルダは `scripts/`（グラフ構築・学習）で構成しています。Metal_complex側はこれに加えて、評価・推論の再現用に学習済みモデル（`models/`）と比較結果（`Metal_complex/results/`）を格納しています。元データ・PFP記述子・学習済みグラフはサイズの都合上、本リポジトリには含めずローカルでのみ管理しています。

## 共通手法

- アーキテクチャ: EGNN(E(n)-Equivariant Graph Neural Network)、node_dec → pooling → graph_dec の2段デコーダ構成
- 入力特徴: 原子番号・座標に加え、PFP記述子をノード特徴として付与
- 比較: PFP記述子なし(baseline)と PFP記述子あり(pfp)の2構成でMAEを比較
- batch_size: 96
