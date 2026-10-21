# Organic molecules (QM9)

[日本語](./README_ja.md)

Property prediction for the QM9 dataset (~130k small organic molecules, B3LYP/6-31G(2df,p); [Ramakrishnan et al., *Sci. Data* 2014](https://doi.org/10.1038/sdata.2014.22)) with EGNN and EGNN-PFP.

## Targets (12)

| Folder | Target | Unit | EGNN | EGNN-PFP |
|---|---|---|---:|---:|
| [`QM9_dipole`](./QM9_dipole) | Dipole moment μ | D | 0.0285 | **0.0216** |
| [`QM9_polarizability`](./QM9_polarizability) | Isotropic polarizability α | Bohr³ | 0.0610 | **0.0607** |
| [`QM9_HOMO`](./QM9_HOMO) | HOMO energy ε_HOMO | meV | 28.3 | **22.7** |
| [`QM9_LUMO`](./QM9_LUMO) | LUMO energy ε_LUMO | meV | 22.7 | **21.2** |
| [`QM9_HOMO_LUMO_gap`](./QM9_HOMO_LUMO_gap) | HOMO–LUMO gap Δε | meV | 47.9 | **37.7** |
| [`QM9_R2`](./QM9_R2) | Electronic spatial extent ⟨R²⟩ | Bohr² | **0.0651** | 0.165 |
| [`QM9_ZPVE`](./QM9_ZPVE) | Zero-point vibrational energy | meV | 1.61 | **1.33** |
| [`QM9_U0`](./QM9_U0) | Internal energy at 0 K U₀ | meV | 11.0 | **9.64** |
| [`QM9_U`](./QM9_U) | Internal energy at 298.15 K U | meV | 10.9 | **9.71** |
| [`QM9_H`](./QM9_H) | Enthalpy H | meV | 11.4 | **9.52** |
| [`QM9_G`](./QM9_G) | Free energy G | meV | 11.8 | **9.79** |
| [`QM9_Cv`](./QM9_Cv) | Heat capacity C_v | cal/mol·K | 0.0322 | **0.0269** |

Test MAE (n = 12,985) of the model with the lowest validation MAE. All models: batch size 96, learning rate 5×10⁻⁴, 1,000 epochs without early stopping.

## Folder structure

```
QM9_xxx/
├── README.md        # target, result, scripts and settings
└── scripts/
    ├── 1_import_data.py     # QM9 → one .xyz per molecule
    ├── 2_build_graph.py     # baseline / PFP graphs + random split (seed 42)
    ├── 3_train_baseline.py  # EGNN without PFP descriptors
    └── 4_train_pfp.py       # EGNN-PFP
```

Some folders contain additional plotting/evaluation scripts (`5_*.py`, `6_*.py`). Data, PFP descriptors (256-dim, ωB97XD mode), graphs and checkpoints are not included; see the [top-level README](../README.md#reproducing-the-results).
