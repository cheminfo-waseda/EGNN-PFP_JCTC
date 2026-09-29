# Paper

[日本語](./README_ja.md)

**Impact of Local Descriptors Derived from Machine Learning Potentials in Graph Neural Networks for Molecular Property Prediction**

Ryoichi Uchiyama, Yuya Nakajima, Yuta Tanaka, Junji Seino

- Department of Chemistry and Biochemistry, School of Advanced Science and Engineering, Waseda University
- Waseda Research Institute for Science and Engineering, Waseda University
- AI Innovation Department, ENEOS Holdings, Inc.

Preprint: [arXiv:2602.03046](https://arxiv.org/abs/2602.03046) · Submitted to *J. Chem. Theory Comput.*

The paper proposes EGNN-PFP, which adds atomic descriptors from the PFP neural network potential (obtained via Matlantis) to the node features of an E(n)-equivariant graph neural network, and compares it with an EGNN baseline without these descriptors and with other 3D GNNs (SchNet, DimeNet++, PaiNN, ViSNet, …).

**Difference between the arXiv preprint and this repository.** The preprint evaluates transition-metal complexes on **tmQM (5 targets: μ, Δε, ε_HOMO, ε_LUMO, metal charge)**. This repository contains the version prepared for JCTC, which uses **tmQMg (8 targets)** instead and adds the u-NatQ / d-NatQ comparison. The QM9 experiments (12 targets) are the same as in the preprint.
