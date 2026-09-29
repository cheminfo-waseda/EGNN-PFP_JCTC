# QM9_U

**Target:** Internal energy at 298.15 K U (meV) · **Dataset:** QM9 · **Models:** EGNN (baseline) vs EGNN-PFP

[日本語](./README_ja.md)

## Result (test MAE)

| Model | MAE (meV) |
|---|---:|
| EGNN (baseline) | 12.9 |
| EGNN-PFP | 10.1 |

Source: Uchiyama et al., arXiv:2602.03046, Table 3.

## Scripts

Run in this order (see the [top-level README](../../README.md#reproducing-the-results) for data preparation and path settings).

| Script | Purpose |
|---|---|
| `scripts/1_import_data.py` | Download QM9 via PyTorch Geometric and write one `.xyz` per molecule with the target in the comment line |
| `scripts/2_build_graph.py` | Build baseline and PFP graphs (`.pt`) and the random split (seed 42) |
| `scripts/3_train_baseline.py` | Train EGNN without PFP descriptors |
| `scripts/4_train_pfp.py` | Train EGNN-PFP |
| `scripts/5_evaluate_pfp.py` | Evaluate the trained pfp model on the test set |
| `scripts/6_make_plots.py` | Plot learning curves / parity plots |

## Training settings (as in the scripts)

- Optimizer: Adam, initial learning rate 5e-4, cosine annealing, 1,000 epochs
- Batch size: 32
- Fully connected graphs (no distance cutoff), coordinate updates disabled
- Inputs: baseline = one-hot atom type H/C/N/O/F (5-dim), no edge features; EGNN-PFP = 261-dim node features (PFP 256 + atomic number + 4 geometric), 4-dim edge features
- Split: random, ratio 100k : 18k : 13k (train : val : test), seed 42
