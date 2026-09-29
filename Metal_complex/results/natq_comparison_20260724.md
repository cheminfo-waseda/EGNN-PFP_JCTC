# EGNN / EGNN-PFP vs u-NatQ / d-NatQ on tmQMg (2026-07-24)

[日本語](./natq_comparison_20260724_ja.md)

All models are evaluated on the same tmQMg test set (n = 7,220) for 8 targets.

**Reference models.** u-NatQ and d-NatQ are the Gilmer-MPNN models of the tmQMg paper
([Kneiding et al., *Digital Discovery* 2023](https://doi.org/10.1039/D2DD00129B)), operating on the NBO-based
u-NatQG / d-NatQG graph representations. We retrained them with the original training code
(`scripts/Gilmer-MPNN/ml.py` of [uiocompcat/tmQMg](https://github.com/uiocompcat/tmQMg)) on **exactly the same split**
as EGNN / EGNN-PFP (`split_ids.json`: train 57,756 / validation 7,220 / test 7,220). The NatQ training data therefore
do not overlap with the test set used here.

**Evaluation.** The original tmQMg evaluation pipeline silently drops molecules whose graphs are disconnected
(e.g. complexes with counter-ions), leaving 6,964–7,069 test molecules. To compare on identical molecules we
re-evaluated the NatQ checkpoints on all 7,220 test molecules without this exclusion (no retraining was done for
this re-evaluation).

**Inputs.** EGNN-PFP uses the PFP descriptors and, as an edge feature, the Wiberg bond orders from tmQM.
The EGNN baseline uses neither. The NatQ models use NBO-derived node/edge features.

## Results (test MAE, n = 7,220 for every model)

| Target | Unit | EGNN (baseline) | EGNN-PFP | u-NatQ | d-NatQ | Best |
|---|---|---:|---:|---:|---:|---|
| HOMO | Hartree | 0.018504 | 0.003698 | **0.003217** | 0.003857 | u-NatQ |
| LUMO | Hartree | 0.018366 | 0.004099 | **0.003513** | 0.004397 | u-NatQ |
| HOMO–LUMO gap | Hartree | 0.009887 | **0.004345** | 0.006417 | 0.006863 | EGNN-PFP |
| Dipole moment | Debye | 0.7177 | **0.3394** | 0.9092 | 0.9132 | EGNN-PFP |
| Polarisability | Bohr³ | 5.2226 | **2.7387** | 5.1770 | 5.0360 | EGNN-PFP |
| Entropy | cal/mol/K | 1.5442 | **1.3226** | 1.9572 | 2.0568 | EGNN-PFP |
| Heat capacity | cal/mol/K | 0.4178 | **0.1879** | 0.2056 | 0.2160 | EGNN-PFP |
| Gibbs energy correction | Hartree | 0.0010139 | **0.0007010** | 0.0010706 | 0.0012034 | EGNN-PFP |

Bold marks the lowest MAE in each row.

## Summary

- EGNN-PFP gives the lowest MAE for 6 of 8 targets (HOMO–LUMO gap, dipole moment, polarisability, entropy, heat capacity, Gibbs energy correction).
- u-NatQ is best for HOMO and LUMO.
- The EGNN baseline (no PFP descriptors, no bond orders) is worse than u-NatQ / d-NatQ for most targets.

## Files

- EGNN / EGNN-PFP checkpoints: `../tmQMg_*/models/best_{baseline,pfp}_model.pth`
- u-NatQ / d-NatQ checkpoints: `../tmQMg_*/models/{uNatQ,dNatQ}_*.pt`
- Raw numbers (MAE, R², split sizes): [`natq_full_results_20260724.json`](./natq_full_results_20260724.json)
- Evaluation scripts (`parse_graphs_once_v2.py`, `eval_one_v2.py`) were run inside a local copy of the tmQMg repository and are not included here.
