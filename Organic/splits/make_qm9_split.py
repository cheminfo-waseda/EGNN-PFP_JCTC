#!/usr/bin/env python3
"""QM9 train/val/test split of Cormorant (Anderson et al. 2019) / EGNN (Satorras et al. 2021).

Reproduces gen_splits_gdb9() of the EGNN repository (qm9/data/prepare/qm9.py):
exclude the 3,054 uncharacterized molecules, np.random.seed(0), permutation,
train 100,000 / val 17,748 / test 13,083.
Molecules are named mol_{i:06d} after their index i in torch_geometric.datasets.QM9,
whose entry i carries the GDB-9 index (0-based) in data.idx.
"""
import json
import sys

import numpy as np
from torch_geometric.datasets import QM9

if __name__ == "__main__":
    root, uncharacterized, out = sys.argv[1], sys.argv[2], sys.argv[3]
    DESCRIPTION = 'QM9 split of Cormorant (Anderson et al. 2019) / EGNN (Satorras et al. 2021): 3,054 uncharacterized molecules excluded, np.random.seed(0), train 100,000 / val 17,748 / test 13,083. gdb_id is the 1-based GDB-9 index; pyg_index is the index in torch_geometric.datasets.QM9 (molecule file mol_{pyg_index:06d}.xyz in the scripts).'

    excluded = [int(l.split()[0]) - 1 for l in open(uncharacterized) if l.split() and l.split()[0].isdigit()]
    assert len(excluded) == 3054, len(excluded)
    Ngdb9 = 133885
    included_idxs = np.array(sorted(set(range(Ngdb9)) - set(excluded)))
    Nmols = Ngdb9 - 3054
    Ntrain = 100000
    Ntest = int(0.1 * Nmols)
    Nvalid = Nmols - (Ntrain + Ntest)
    np.random.seed(0)
    data_perm = np.random.permutation(Nmols)
    train, valid, test, extra = np.split(data_perm, [Ntrain, Ntrain + Nvalid, Ntrain + Nvalid + Ntest])
    assert len(extra) == 0

    ds = QM9(root)
    gdb_idx = ds._data.idx.view(-1).tolist() if hasattr(ds, "_data") else ds.data.idx.view(-1).tolist()
    assert len(gdb_idx) == Nmols and sorted(gdb_idx) == included_idxs.tolist()
    pyg_of = {g: i for i, g in enumerate(gdb_idx)}
    split = {"description": DESCRIPTION}
    for s, ix in [("train", train), ("val", valid), ("test", test)]:
        g = included_idxs[ix].tolist()
        split[s] = {"gdb_id": [x + 1 for x in g], "pyg_index": [pyg_of[x] for x in g]}
    json.dump(split, open(out, "w"))
    print({s: len(split[s]["gdb_id"]) for s in ("train", "val", "test")})
