# QM9 split

The models in the paper use the QM9 split of Cormorant ([Anderson et al., 2019](https://arxiv.org/abs/1906.04015)), which EGNN ([Satorras et al., 2021](https://arxiv.org/abs/2102.09844)) also uses: the 3,054 uncharacterized molecules are removed from the 133,885 GDB-9 molecules, and the remaining 130,831 are permuted with `np.random.seed(0)` into 100,000 train / 17,748 validation / 13,083 test molecules.

| File | Content |
|---|---|
| `make_qm9_split.py` | Reproduces `gen_splits_gdb9()` of Cormorant / EGNN and writes `qm9_split.json` |
| `qm9_split.json` | For each of `train`, `val`, `test`: `gdb_id` (1-based GDB-9 index) and `pyg_index` (index in `torch_geometric.datasets.QM9`; molecule file `mol_{pyg_index:06d}.xyz` in the scripts) |
| `resplit_graphs.py` | Re-partitions the graphs written by `2_build_graph.py` into this split (`graphs_*_official`, read by the training scripts) |

`qm9_split.json` was also rebuilt independently with Cormorant's own `gen_splits_gdb9()`; the train, validation and test sets agree molecule by molecule.

```
python make_qm9_split.py <PyG QM9 root> <uncharacterized.txt> qm9_split.json
python resplit_graphs.py <graphs_..._perfect> <graphs_..._official> qm9_split.json <PyG QM9 root>
```
