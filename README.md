# EGNN-PFP: Machine-learning-potential descriptors for molecular property prediction

[日本語](./README_ja.md)

This repository contains the code and trained models for **EGNN-PFP**, an E(n)-equivariant graph neural network (EGNN) whose atom features are augmented with 256-dimensional atomic descriptors taken from the universal neural network potential **PFP** (Preferred Potential, available through [Matlantis](https://matlantis.com/)).

> R. Uchiyama, Y. Nakajima, Y. Tanaka, J. Seino, *Impact of Local Descriptors Derived from Machine Learning Potentials in Graph Neural Networks for Molecular Property Prediction*, [arXiv:2602.03046](https://arxiv.org/abs/2602.03046) (submitted to *J. Chem. Theory Comput.*).

Compared with the arXiv preprint, this version replaces the transition-metal-complex benchmark **tmQM (5 targets)** with **tmQMg (8 targets)** and adds a comparison with the u-NatQ / d-NatQ reference models of the tmQMg paper. For QM9, all 24 models were retrained under unified settings (batch 96, learning rate 5×10⁻⁴, 1,000 epochs without early stopping), and test-set MAEs are reported.

## Repository layout

| Directory | Molecules | Dataset | Contents |
|---|---|---|---|
| [`Organic/`](./Organic) | Small organic molecules | QM9, 12 targets | scripts |
| [`Metal_complex/`](./Metal_complex) | Transition-metal complexes | tmQMg, 8 targets | scripts, trained models, comparison results |
| [`paper/`](./paper) | — | — | bibliographic information |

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

### QM9 (test MAE, n = 12,985)

| Target | Unit | EGNN | EGNN-PFP |
|---|---|---:|---:|
| μ | D | 0.0285 | **0.0216** |
| α | Bohr³ | 0.0610 | **0.0607** |
| ε_HOMO | meV | 28.3 | **22.7** |
| ε_LUMO | meV | 22.7 | **21.2** |
| Δε | meV | 47.9 | **37.7** |
| ⟨R²⟩ | Bohr² | **0.0651** | 0.165 |
| ZPVE | meV | 1.61 | **1.33** |
| U₀ | meV | 11.0 | **9.64** |
| U | meV | 10.9 | **9.71** |
| H | meV | 11.4 | **9.52** |
| G | meV | 11.8 | **9.79** |
| C_v | cal/mol·K | 0.0322 | **0.0269** |

## Reproducing the results

### 1. Environment

The scripts were run with:

| Package | QM9 | tmQMg |
|---|---|---|
| Python | 3.10.18 | 3.10.20 |
| PyTorch | 2.0.1 (CUDA 11.7) | 2.3.1 (CUDA 12.1) |
| PyTorch Geometric | 2.6.1 | 2.8.0 |
| torch-scatter | 2.1.2 | 2.1.2 |
| NumPy | 1.26.4 | 2.2.6 |
| pandas / scikit-learn | 2.3.3 / 1.7.2 | 2.3.3 / 1.7.2 |
| matplotlib, tqdm | — | — |

GPUs: NVIDIA Tesla V100 (16/32 GB) and GeForce RTX 4080 SUPER.

### 2. Data

| Data | Source | Used by |
|---|---|---|
| QM9 | downloaded automatically by `torch_geometric.datasets.QM9` in `1_import_data.py` | `Organic/` |
| tmQMg structures and targets (`xyz/`, `tmQMg_properties_and_targets.csv`) | [uiocompcat/tmQMg](https://github.com/uiocompcat/tmQMg) | `Metal_complex/` |
| tmQMg split (`split_ids.json`) | generated from the tmQMg CSV: 2,390 outliers listed in tmQMg's `scripts/outliers.txt` removed, then 80/10/10 split stratified by metal centre (seed 42) → 57,756 / 7,220 / 7,220 | `Metal_complex/` |
| Wiberg bond orders (`tmQM_X*.BO.gz`) | [uiocompcat/tmQM](https://github.com/uiocompcat/tmQM) | `Metal_complex/` (EGNN-PFP only) |
| PFP descriptors | computed on Matlantis (PFP v8; ωB97XD mode for QM9, r2SCAN mode for metal complexes). Requires a Matlantis licence and cannot be redistributed. Stored as `.npz` files keyed by the `.xyz` file name, each value an `(n_atoms, 256)` array | both (EGNN-PFP only) |

### 3. Paths and helper module

The scripts were written for our cluster and contain **absolute paths** (e.g. `/home/users/...`) near the top of each file (`BASE_DIR`, `TMQMG_DATA_DIR`, `DESCRIPTOR_B3LYP_PATH`, `PFP_DESCRIPTOR_PATHS`, `BOND_ORDER_FILE`, output directories). Edit them to point to your own copies of the data.

The graph-building scripts import `build_node_features`, `build_edges` and `build_edges_fully_connected` from a helper module `build_graph_utils.py` (added to `sys.path` via `BASE_DIR`). These functions compute the node and edge features described in [Method in brief](#method-in-brief).

### 4. Running

For each target folder, run the scripts in numerical order:

- **QM9** (`Organic/QM9_*/scripts/`): `1_import_data.py` → `2_build_graph.py` → `3_train_baseline.py` → `4_train_pfp.py` (→ plotting/evaluation scripts where present)
- **tmQMg** (`Metal_complex/tmQMg_*/scripts/`): `01_make_graph.py` → `02_train_egnn_pfp_richdec_bs96.py` / `03_train_egnn_baseline_richdec_bs96.py`

A single GPU is sufficient; each training run writes its checkpoints, history and parity plots to the output directory set in the script.

### 5. Using the trained tmQMg models

```python
import torch
ckpt = torch.load("Metal_complex/tmQMg_homo/models/best_pfp_model.pth", map_location="cpu", weights_only=False)
# ckpt keys: epoch, model_state_dict, optimizer_state_dict, train_loss, train_mae, val_mae, history, model_type
# Build the model with the class defined in the matching training script, e.g.
#   model = EGNN_PFP_HOMO(input_dim=261, hidden_dim=128, edge_dim=5, num_layers=7)
#   model.load_state_dict(ckpt["model_state_dict"])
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
