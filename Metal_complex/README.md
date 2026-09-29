# Transition-metal complexes (tmQMg)

[日本語](./README_ja.md)

Property prediction for the tmQMg dataset (transition-metal complexes with DFT properties; [Kneiding et al., *Digital Discovery* 2023](https://doi.org/10.1039/D2DD00129B)) with EGNN and EGNN-PFP. This replaces the tmQM benchmark (5 targets) used in the arXiv preprint.

## Targets (8) and results (test MAE, n = 7,220)

| Folder | Target | Unit | EGNN | EGNN-PFP | u-NatQ | d-NatQ |
|---|---|---|---:|---:|---:|---:|
| [`tmQMg_homo`](./tmQMg_homo) | HOMO energy ε_HOMO | Hartree | 0.018504 | 0.003698 | **0.003217** | 0.003857 |
| [`tmQMg_lumo`](./tmQMg_lumo) | LUMO energy ε_LUMO | Hartree | 0.018366 | 0.004099 | **0.003513** | 0.004397 |
| [`tmQMg_homo_lumo_gap`](./tmQMg_homo_lumo_gap) | HOMO–LUMO gap Δε | Hartree | 0.009887 | **0.004345** | 0.006417 | 0.006863 |
| [`tmQMg_dipole`](./tmQMg_dipole) | Dipole moment μ | Debye | 0.7177 | **0.3394** | 0.9092 | 0.9132 |
| [`tmQMg_polarisability`](./tmQMg_polarisability) | Isotropic polarisability α | Bohr³ | 5.2226 | **2.7387** | 5.1770 | 5.0360 |
| [`tmQMg_entropy`](./tmQMg_entropy) | Entropy S | cal/mol/K | 1.5442 | **1.3226** | 1.9572 | 2.0568 |
| [`tmQMg_heat_capacity`](./tmQMg_heat_capacity) | Heat capacity C_v | cal/mol/K | 0.4178 | **0.1879** | 0.2056 | 0.2160 |
| [`tmQMg_gibbs_energy_correction`](./tmQMg_gibbs_energy_correction) | Gibbs energy correction | Hartree | 0.0010139 | **0.0007010** | 0.0010706 | 0.0012034 |

u-NatQ / d-NatQ are the tmQMg paper's Gilmer-MPNN models, retrained by us on the same split. Details: [`results/natq_comparison_20260724.md`](./results/natq_comparison_20260724.md). Parity plots for EGNN vs EGNN-PFP: [`results/grid_8props_2x4_richdec_bs96.png`](./results/grid_8props_2x4_richdec_bs96.png).

## Folder structure

```
tmQMg_xxx/
├── README.md
├── scripts/
│   ├── 01_make_graph.py                        # baseline / PFP graphs from split_ids.json
│   ├── 02_train_egnn_pfp_richdec_bs96.py       # EGNN-PFP
│   └── 03_train_egnn_baseline_richdec_bs96.py  # EGNN baseline
└── models/
    ├── best_pfp_model.pth, best_baseline_model.pth   # EGNN checkpoints
    └── uNatQ_*.pt, dNatQ_*.pt                         # Gilmer-MPNN reference checkpoints
results/
├── grid_8props_2x4_richdec_bs96.png   # parity plots, 8 targets
├── natq_comparison_20260724.md        # comparison with u-NatQ / d-NatQ
└── natq_full_results_20260724.json    # raw numbers
```

`richdec_bs96` in the script names stands for the two-stage readout (node decoder → pooling → graph decoder) and batch size 96. Data, PFP descriptors (256-dim, r2SCAN mode), bond orders and graphs are not included; see the [top-level README](../README.md#reproducing-the-results).
