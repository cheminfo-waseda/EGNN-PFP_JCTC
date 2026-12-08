# Paper

[日本語](./README_ja.md)

**Impact of Local Descriptors Derived from Machine Learning Potentials in Graph Neural Networks for Molecular Property Prediction**

Ryoichi Uchiyama, Yuya Nakajima, Yuta Tanaka, Junji Seino

- Department of Chemistry and Biochemistry, School of Advanced Science and Engineering, Waseda University
- Waseda Research Institute for Science and Engineering, Waseda University
- AI Innovation Department, ENEOS Holdings, Inc.

Preprint: [arXiv:2602.03046](https://arxiv.org/abs/2602.03046) · Submitted to *J. Chem. Theory Comput.*

The paper proposes EGNN-PFP, which adds atomic descriptors from the PFP neural network potential (obtained via Matlantis) to the node features of an E(n)-equivariant graph neural network, and compares it with an EGNN baseline without these descriptors and with other 3D GNNs (SchNet, DimeNet++, PaiNN, ViSNet, …).

**Difference between the arXiv preprint and this repository.** The preprint evaluates transition-metal complexes on **tmQM (5 targets: μ, Δε, ε_HOMO, ε_LUMO, metal charge)**. This repository contains the version prepared for JCTC, which uses **tmQMg (8 targets)** instead and adds the u-NatQ / d-NatQ comparison. For QM9 (12 targets), the training settings were unified across all 24 models (batch size 96, learning rate 5×10⁻⁴, 1,000 epochs without early stopping); the thermochemical properties (ZPVE, U₀, U, H, G, C_v) and the EGNN-PFP model for Δε were retrained accordingly, and test-set MAEs are reported. All QM9 models use the Cormorant / EGNN split (100,000 / 17,748 / 13,083; see [`../Organic/splits/`](../Organic/splits)).

`figures/make_parity_figures.py` draws Figure 2 (tmQMg parity plots) from [`../Metal_complex/results/predictions/`](../Metal_complex/results/predictions).
