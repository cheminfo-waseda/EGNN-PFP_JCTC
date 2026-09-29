# tmQMg_homo_lumo_gap

**Target:** HOMO–LUMO gap Δε (Hartree; tmQMg column `tzvp_homo_lumo_gap`) · **Dataset:** tmQMg · **Models:** EGNN (baseline) vs EGNN-PFP

[日本語](./README_ja.md)

## Result (test MAE, n = 7,220)

| Model | MAE (Hartree) |
|---|---:|
| EGNN (baseline) | 0.009887 |
| EGNN-PFP | **0.004345** |
| u-NatQ (Gilmer-MPNN, reference) | 0.006417 |
| d-NatQ (Gilmer-MPNN, reference) | 0.006863 |

All four models were trained and evaluated on the same split. Details: [`../results/natq_comparison_20260724.md`](../results/natq_comparison_20260724.md).

## Contents

```
tmQMg_homo_lumo_gap/
├── scripts/
│   ├── 01_make_graph.py                        # build baseline and PFP graphs (.pt) using split_ids.json
│   ├── 02_train_egnn_pfp_richdec_bs96.py       # train EGNN-PFP
│   └── 03_train_egnn_baseline_richdec_bs96.py  # train EGNN baseline (no PFP descriptors)
└── models/
    ├── best_pfp_model.pth         # EGNN-PFP checkpoint
    ├── best_baseline_model.pth    # EGNN baseline checkpoint
    ├── uNatQ_tzvp_homo_lumo_gap.pt   # reference: Gilmer-MPNN on u-NatQG graphs (state_dict)
    └── dNatQ_tzvp_homo_lumo_gap.pt   # reference: Gilmer-MPNN on d-NatQG graphs (state_dict)
```

EGNN checkpoints are the epochs with the lowest validation MAE within 500 epochs (baseline: epoch 414, EGNN-PFP: epoch 353; stored in the `epoch` key). Each `.pth` is a dict with `model_state_dict`, `optimizer_state_dict`, `val_mae`, `history` and `model_type`; the model classes are defined in the corresponding training script. The NatQ checkpoints are plain `state_dict`s for the Gilmer-MPNN implementation in [uiocompcat/tmQMg](https://github.com/uiocompcat/tmQMg) (`scripts/Gilmer-MPNN/nets.py`).

## Settings (as in the scripts)

- EGNN: 7 layers, hidden dim 128, coordinate updates disabled, distance cutoff 5.0 Å
- Two-stage readout: node decoder → mean pooling → graph decoder
- Node features: baseline 5-dim; EGNN-PFP 261-dim (256-dim PFP descriptor + 5)
- Edge features: baseline 1-dim (distance); EGNN-PFP 5-dim (distance, PFP cosine similarity, PFP distance, distance × similarity, Wiberg bond order from tmQM)
- Adam (lr 5e-4), cosine annealing to 1e-7, 500 epochs, batch size 96
- Split: `split_ids.json` (stratified by metal centre, 80/10/10, seed 42)
