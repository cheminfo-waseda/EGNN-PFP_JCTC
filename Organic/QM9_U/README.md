# QM9_U

**Target:** Internal energy at 298.15 K U (meV) · **Dataset:** QM9 · **Models:** EGNN (baseline) vs EGNN-PFP

[日本語](./README_ja.md)

## Result (test MAE)

| Model | MAE (meV) |
|---|---:|
| EGNN (baseline) | 11.8 |
| EGNN-PFP | 9.30 |

Test-set MAE (n = 13,083) of the model with the lowest validation MAE.

## Scripts

Run in this order (see the [top-level README](../../README.md#reproducing-the-results) for data preparation and path settings).

| Script | Purpose |
|---|---|
| `scripts/1_import_data.py` | Download QM9 via PyTorch Geometric and write one `.xyz` per molecule with the target in the comment line |
| `scripts/2_build_graph.py` | Build baseline and PFP graphs (`.pt`) with a provisional random split (seed 42) |
| [`../splits/resplit_graphs.py`](../splits/resplit_graphs.py) | Re-partition the graphs into the Cormorant / EGNN split used in the paper (`*_official` graphs read by the training scripts) |
| `scripts/3_train_baseline.py` | Train EGNN without PFP descriptors |
| `scripts/4_train_pfp.py` | Train EGNN-PFP |
| `scripts/5_evaluate_pfp.py` | Evaluate the trained pfp model on the test set |
| `scripts/6_make_plots.py` | Plot learning curves / parity plots |

## Trained models

```
models/
├── best_pfp_model.pth        # EGNN-PFP checkpoint
└── best_baseline_model.pth   # EGNN baseline checkpoint
```

Checkpoints of the epoch with the lowest validation MAE within 1,000 epochs (baseline: epoch 974, EGNN-PFP: epoch 986; stored in the `epoch` key). Each `.pth` is a dict with `model_state_dict`, `optimizer_state_dict`, `val_mae`, `history` and the target normalization (`mean`, `mad`); the model classes are defined in the corresponding training script. Test-set predictions of these models are in [`../results/predictions/`](../results/predictions).

## Training settings (as in the scripts)

- Optimizer: Adam (β₁ = 0.9, β₂ = 0.999), initial learning rate 5e-4, weight decay 1e-8 (effectively none), cosine annealing to 1e-7 over 1,000 epochs; no early stopping, the epoch with the lowest validation MAE is kept
- Batch size: 96
- Fully connected graphs (no distance cutoff), coordinate updates disabled, attention on, gradient clipping 1.0
- Target normalization: MAD normalization (train mean/MAD)
- Inputs: baseline = one-hot atom type H/C/N/O/F (5-dim), no edge features; EGNN-PFP = 261-dim node features (PFP 256 + atomic number + 4 geometric), 4-dim edge features
- Split: Cormorant / EGNN split (Anderson et al. 2019; 3,054 uncharacterized molecules excluded, seed 0), 100,000 / 17,748 / 13,083 molecules (train / val / test); molecule IDs in [`../splits/qm9_split.json`](../splits/qm9_split.json)
