#!/usr/bin/env python3
"""Re-partition the *_perfect graphs of one QM9 target into the Cormorant / EGNN split.

usage: resplit_graphs.py <graphs_..._perfect dir> <graphs_..._official dir> <qm9_split.json> <PyG QM9 root>

2_build_graph.py writes fully connected graphs with a random split (seed 42). The models in
the paper were trained on the Cormorant / EGNN split (100,000 / 17,748 / 13,083) instead.
Graphs are not rebuilt: node/edge features and targets are unchanged, only the train/val/test
assignment follows qm9_split.json (made by make_qm9_split.py). Each graph's coordinates are
checked against torch_geometric.datasets.QM9 entry i (molecule mol_{i:06d}).
"""
import json
import os
import sys

import torch
from torch_geometric.datasets import QM9

if __name__ == "__main__":
    src, dst, split_json, qm9_root = sys.argv[1:5]
    split = {s: [f"mol_{i:06d}.xyz" for i in v["pyg_index"]]
             for s, v in json.load(open(split_json)).items() if s in ("train", "val", "test")}
    ds = QM9(qm9_root)
    pos_all, slices = ds._data.pos, ds.slices["pos"]

    graphs = {}
    for s in ["train", "val", "test"]:
        for g in torch.load(os.path.join(src, f"{s}_graphs.pt"), weights_only=False):
            graphs[g.mol_id] = g
    assert len(graphs) == 130831, len(graphs)
    bad = 0
    for name, g in graphs.items():
        i = int(name[4:10])
        p = pos_all[slices[i]:slices[i + 1]]
        if p.shape != g.pos.shape or (p - g.pos.float()).abs().max() > 1e-4:
            bad += 1
    assert bad == 0, f"{bad} graphs do not match PyG QM9 coordinates"
    os.makedirs(dst, exist_ok=True)
    for s in ["train", "val", "test"]:
        torch.save([graphs[m] for m in split[s]], os.path.join(dst, f"{s}_graphs.pt"))
    json.dump({"source": src, "split": "Cormorant/EGNN official (seed 0)",
               "sizes": {s: len(split[s]) for s in split}}, open(os.path.join(dst, "split_info.json"), "w"), indent=2)
    print(dst, {s: len(split[s]) for s in split}, "coords OK")
