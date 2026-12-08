# EGNN-PFP: Machine-learning-potential descriptors for molecular property prediction

[日本語](./README_ja.md)

This repository contains the code and trained models for **EGNN-PFP**, an E(n)-equivariant graph neural network (EGNN) whose atom features are augmented with 256-dimensional atomic descriptors taken from the universal neural network potential **PFP** (Preferred Potential, available through [Matlantis](https://matlantis.com/)).

> R. Uchiyama, Y. Nakajima, Y. Tanaka, J. Seino, *Impact of Local Descriptors Derived from Machine Learning Potentials in Graph Neural Networks for Molecular Property Prediction*, [arXiv:2602.03046](https://arxiv.org/abs/2602.03046) (submitted to *J. Chem. Theory Comput.*).

Compared with the arXiv preprint, this version replaces the transition-metal-complex benchmark **tmQM (5 targets)** with **tmQMg (8 targets)** and adds a comparison with the u-NatQ / d-NatQ reference models of the tmQMg paper. For QM9, all 24 models were retrained under unified settings (batch 96, learning rate 5×10⁻⁴, 1,000 epochs without early stopping) on the Cormorant / EGNN split (100,000 / 17,748 / 13,083), and test-set MAEs are reported.

## Repository layout

| Directory | Molecules | Dataset | Contents |
|---|---|---|---|
| [`Organic/`](./Organic) | Small organic molecules | QM9, 12 targets | scripts, trained models, split, test-set predictions |
| [`Metal_complex/`](./Metal_complex) | Transition-metal complexes | tmQMg, 8 targets | scripts, trained models, split, test-set predictions, comparison results |
| [`paper/`](./paper) | — | — | bibliographic information, Figure 2 script |

Each target has its own folder (e.g. `Organic/QM9_HOMO/`, `Metal_complex/tmQMg_homo/`) with a README describing the scripts, settings and results. Raw data, PFP descriptors and pre-built graphs are **not** included (see [Data](#data)).

## Method in brief

For every molecule a graph is built from its 3D structure and fed to an EGNN. The two models compared in each folder differ only in their input features:

| | Node features | Edge features |
|---|---|---|
| **EGNN (baseline), QM9** | one-hot atom type H/C/N/O/F (5-dim), as in the original EGNN | none (squared distance only, inside the message function) |
| **EGNN (baseline), tmQMg** | atomic number + 4 geometric features (5-dim) | distance (1-dim) |
| **EGNN-PFP** | 256-dim PFP descriptor + atomic number + 4 geometric features (261-dim) | distance, cosine similarity and Euclidean distance of the two PFP descriptors, distance × similarity (4-dim); tmQMg additionally uses the Wiberg bond order from tmQM (5-dim) |

The four geometric node features computed in the code are: distance to the geometric centre of the molecule, distance to the nearest atom, mean distance to all other atoms, and the number of atoms within 3.0 Å.

- **Coordinate updates are disabled** in all models (atom positions are used as given).
- QM9: 7 EGNN layers, hidden dim 128, sum pooling, batch size 96, learning rate 5×10⁻⁴, 1,000 epochs without early stopping (the epoch with the lowest validation MAE is kept). Targets of the size-dependent properties (α, ⟨R²⟩, ZPVE, U₀, U, H, G, C_v) are MAD-normalized; μ, ε_HOMO, ε_LUMO and Δε are not.
- tmQMg: 7 EGNN layers, hidden dim 128, two-stage readout (node decoder → pooling → graph decoder; sum pooling for μ and α, mean pooling otherwise), batch size 96, 500 epochs.

Per-target details are given in each folder's README.

## Results

### tmQMg (test set, n = 7,220; MAE)

| Target | Unit | EGNN | EGNN-PFP | u-NatQ | d-NatQ |
|---|---|---:|---:|---:|---:|
| ε_HOMO | Hartree | 0.018504 | 0.003698 | **0.003217** | 0.003857 |
| ε_LUMO | Hartree | 0.018366 | 0.004099 | **0.003513** | 0.004397 |
| Δε (HOMO–LUMO gap) | Hartree | 0.009887 | **0.004345** | 0.006417 | 0.006863 |
| μ | Debye | 0.7177 | **0.3394** | 0.9092 | 0.9132 |
| α | Bohr³ | 5.2226 | **2.7387** | 5.1770 | 5.0360 |
| S | cal/mol/K | 1.5442 | **1.3226** | 1.9572 | 2.0568 |
| C_v | cal/mol/K | 0.4178 | **0.1879** | 0.2056 | 0.2160 |
| ΔG correction | Hartree | 0.0010139 | **0.0007010** | 0.0010706 | 0.0012034 |

u-NatQ / d-NatQ are the Gilmer-MPNN models of the tmQMg paper ([Kneiding et al., *Digital Discovery* 2023](https://doi.org/10.1039/D2DD00129B)), retrained by us with the original code on **the same train/validation/test split** as EGNN / EGNN-PFP. See [`Metal_complex/results/natq_comparison_20260724.md`](./Metal_complex/results/natq_comparison_20260724.md).

### QM9 (test MAE, n = 13,083)

| Target | Unit | EGNN | EGNN-PFP |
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

## Reproducing the results

### 1. Environment

The scripts were run with the versions below; they are listed in [`requirements_qm9.txt`](./requirements_qm9.txt) and [`requirements_tmqmg.txt`](./requirements_tmqmg.txt). Use separate environments, since the two differ (e.g. PyTorch 2.0.1 / 2.3.1, NumPy 1.26 / 2.2):

```bash
pip install -r requirements_qm9.txt     # Organic/ (QM9)
pip install -r requirements_tmqmg.txt   # Metal_complex/ (tmQMg)
```

| Package | QM9 | tmQMg |
|---|---|---|
| Python | 3.10.18 | 3.10.20 |
| PyTorch | 2.0.1 (CUDA 11.7) | 2.3.1 (CUDA 12.1) |
| PyTorch Geometric | 2.6.1 | 2.8.0 |
| torch-scatter | 2.1.2 | 2.1.2 |
| NumPy | 1.26.4 | 2.2.6 |
| pandas / scikit-learn | 2.3.3 / 1.7.2 | 2.3.3 / 1.7.2 |
| matplotlib / tqdm | 3.10.6 / 4.67.1 | 3.10.9 / 4.68.4 |

GPUs: NVIDIA Tesla V100 (16/32 GB) and GeForce RTX 4080 SUPER.

### 2. Data

| Data | Source | Used by |
|---|---|---|
| QM9 | downloaded automatically by `torch_geometric.datasets.QM9` in `1_import_data.py` | `Organic/` |
| QM9 split ([`Organic/splits/qm9_split.json`](./Organic/splits/qm9_split.json)) | split of Cormorant (Anderson et al. 2019) / EGNN (Satorras et al. 2021): 3,054 uncharacterized molecules removed, `np.random.seed(0)` permutation → 100,000 / 17,748 / 13,083; made by `make_qm9_split.py` and checked molecule by molecule against Cormorant's `gen_splits_gdb9()` | `Organic/` |
| tmQMg structures and targets (`xyz/`, `tmQMg_properties_and_targets.csv`) | [uiocompcat/tmQMg](https://github.com/uiocompcat/tmQMg) | `Metal_complex/` |
| tmQMg split (`split_ids.json`) | generated from the tmQMg CSV: 2,390 outliers listed in tmQMg's `scripts/outliers.txt` removed, then 80/10/10 split stratified by metal centre (seed 42) → 57,756 / 7,220 / 7,220 | `Metal_complex/` |
| Wiberg bond orders (`tmQM_X*.BO.gz`) | [uiocompcat/tmQM](https://github.com/uiocompcat/tmQM) | `Metal_complex/` (EGNN-PFP only) |
| PFP descriptors | computed on Matlantis (PFP v8; ωB97XD mode for QM9, r2SCAN mode for metal complexes). Requires a Matlantis licence and cannot be redistributed. Stored as `.npz` files keyed by the `.xyz` file name, each value an `(n_atoms, 256)` array | both (EGNN-PFP only) |

### 3. Paths and helper module

All data paths in the scripts (`TMQMG_DATA_DIR`, `DESCRIPTOR_B3LYP_PATH`, `PFP_DESCRIPTOR_PATHS`, `BOND_ORDER_FILE`, graph and output directories) are relative to a data directory set by the environment variable `EGNN_PFP_DATA_DIR` (default: `data/` at the top of this repository):

```bash
export EGNN_PFP_DATA_DIR=/path/to/your/data
```

The sub-paths follow the layout on our cluster (e.g. `QM9_G/graphs_G_qm9_B3LYP_pfp_official`, `tmQMg/...`); place your data accordingly or edit the sub-paths near the top of each script.

The graph-building scripts import `build_node_features`, `build_edges` and `build_edges_fully_connected` from the helper module [`common/build_graph_utils.py`](./common/build_graph_utils.py) (added to `sys.path` via `BASE_DIR`). These functions compute the node and edge features described in [Method in brief](#method-in-brief).

### 4. Running

For each target folder, run the scripts in numerical order:

- **QM9** (`Organic/QM9_*/scripts/`): `1_import_data.py` → `2_build_graph.py` → `Organic/splits/resplit_graphs.py` (Cormorant / EGNN split) → `3_train_baseline.py` → `4_train_pfp.py` (→ plotting/evaluation scripts where present)
- **tmQMg** (`Metal_complex/tmQMg_*/scripts/`): `01_make_graph.py` → `02_train_egnn_pfp_richdec_bs96.py` / `03_train_egnn_baseline_richdec_bs96.py`

A single GPU is sufficient; each training run writes its checkpoints, history and parity plots to the output directory set in the script.

### 5. Using the trained models

```python
import torch
ckpt = torch.load("Metal_complex/tmQMg_homo/models/best_pfp_model.pth", map_location="cpu", weights_only=False)
# ckpt keys: epoch, model_state_dict, optimizer_state_dict, train_loss, train_mae, val_mae, history, model_type
# Build the model with the class defined in the matching training script, e.g.
#   model = EGNN_PFP_HOMO(input_dim=261, hidden_dim=128, edge_dim=5, num_layers=7)
#   model.load_state_dict(ckpt["model_state_dict"])
```

For QM9 (`Organic/QM9_*/models/`), the checkpoints of the 24 models also hold `mean` and `mad` for the targets trained with MAD normalization:

```python
ckpt = torch.load("Organic/QM9_HOMO/models/best_pfp_model.pth", map_location="cpu", weights_only=False)
# ckpt keys: epoch, model_state_dict, optimizer_state_dict, train_loss, train_mae, val_mae, history (+ mean, mad)
#   model = EGNN_Official(in_node_nf=261, in_edge_nf=4, hidden_nf=128, n_layers=7, attention=True, node_attr=True)
#   (baseline: in_node_nf=5; see 3_train_baseline.py / 4_train_pfp.py)
```

## Citation

If you use this code, please cite the paper (see also [`CITATION.cff`](./CITATION.cff)):

```bibtex
@article{uchiyama2026egnnpfp,
  title   = {Impact of Local Descriptors Derived from Machine Learning Potentials in Graph Neural Networks for Molecular Property Prediction},
  author  = {Uchiyama, Ryoichi and Nakajima, Yuya and Tanaka, Yuta and Seino, Junji},
  journal = {arXiv preprint arXiv:2602.03046},
  year    = {2026}
}
```

Please also cite the datasets you use: QM9 (Ramakrishnan et al., *Sci. Data* 2014), tmQM (Balcells & Skjelstad, *J. Chem. Inf. Model.* 2020) and tmQMg (Kneiding et al., *Digital Discovery* 2023).

## License

The code in this repository is released under the [MIT License](./LICENSE). The u-NatQ / d-NatQ checkpoints were trained with the Gilmer-MPNN code of [uiocompcat/tmQMg](https://github.com/uiocompcat/tmQMg) (MIT License, © 2024 Hannes Kneiding). PFP and Matlantis are products of Preferred Computational Chemistry, Inc.; PFP descriptors are not distributed here.
