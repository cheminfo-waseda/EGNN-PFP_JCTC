#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
qm9_xyz_only フォルダ内の .xyz ファイルに原子数行を追加して修復
"""

import os
# Data, descriptors, graphs and outputs live under EGNN_PFP_DATA_DIR (default: <repository>/data).
# Relative paths below follow the layout used on our cluster; adjust them to your copies of the data.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DATA_DIR = os.environ.get("EGNN_PFP_DATA_DIR", os.path.join(REPO_ROOT, "data"))

from pathlib import Path

input_dir = Path(os.path.join(DATA_DIR, "QM9_dipole/qm9_xyz_only"))
output_dir = Path(os.path.join(DATA_DIR, "QM9_dipole/qm9_xyz_fixed"))
if __name__ == "__main__":
    output_dir.mkdir(exist_ok=True)

    xyz_files = sorted(input_dir.glob("*.xyz"))
    print(f"Found {len(xyz_files)} files")

    for xyz_file in xyz_files:
        with open(xyz_file, "r") as f:
            lines = [l for l in f.readlines() if l.strip()]
        natoms = len(lines)
        output_path = output_dir / xyz_file.name
        with open(output_path, "w") as f:
            f.write(f"{natoms}\n")
            f.write("Generated for ASE compatibility\n")
            f.writelines(lines)

    print("✅ 修正完了: 原子数付きxyzを出力しました。")
