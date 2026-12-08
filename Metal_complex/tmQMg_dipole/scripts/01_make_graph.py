#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
tmQMg 双極子モーメント予測用グラフデータ作成
- Baseline (PFPなし): 5次元ノード特徴 + 1次元エッジ特徴
- PFP+BO版: 261次元ノード特徴 + 5次元エッジ特徴（距離+PFP類似度+PFP距離+combined+結合次数）
- 層化分割はsplit_ids.jsonから読み込み
"""

import os
# Data, descriptors, graphs and outputs live under EGNN_PFP_DATA_DIR (default: <repository>/data).
# Relative paths below follow the layout used on our cluster; adjust them to your copies of the data.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DATA_DIR = os.environ.get("EGNN_PFP_DATA_DIR", os.path.join(REPO_ROOT, "data"))

import sys
import os

# build_graph_utils.pyのパス
BASE_DIR = os.path.join(REPO_ROOT, "common")  # location of build_graph_utils.py
sys.path.insert(0, BASE_DIR)

import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from build_graph_utils import build_node_features, build_edges
from torch_geometric.data import Data
import json
import pickle

# ===== 原子番号の辞書 =====
ATOMIC_NUMBERS = {
    'H': 1, 'He': 2, 'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'Ne': 10,
    'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14, 'P': 15, 'S': 16, 'Cl': 17, 'Ar': 18,
    'K': 19, 'Ca': 20, 'Sc': 21, 'Ti': 22, 'V': 23, 'Cr': 24, 'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28, 'Cu': 29, 'Zn': 30,
    'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35, 'Kr': 36,
    'Rb': 37, 'Sr': 38, 'Y': 39, 'Zr': 40, 'Nb': 41, 'Mo': 42, 'Tc': 43, 'Ru': 44, 'Rh': 45, 'Pd': 46, 'Ag': 47, 'Cd': 48,
    'In': 49, 'Sn': 50, 'Sb': 51, 'Te': 52, 'I': 53, 'Xe': 54,
    'Cs': 55, 'Ba': 56, 'La': 57, 'Ce': 58, 'Pr': 59, 'Nd': 60, 'Pm': 61, 'Sm': 62, 'Eu': 63, 'Gd': 64,
    'Tb': 65, 'Dy': 66, 'Ho': 67, 'Er': 68, 'Tm': 69, 'Yb': 70, 'Lu': 71,
    'Hf': 72, 'Ta': 73, 'W': 74, 'Re': 75, 'Os': 76, 'Ir': 77, 'Pt': 78, 'Au': 79, 'Hg': 80,
    'Tl': 81, 'Pb': 82, 'Bi': 83, 'Po': 84, 'At': 85, 'Rn': 86,
}

# ===== パス設定 =====
TMQMG_BASE_DIR = os.path.join(DATA_DIR, "tmQMg_EGNN-PFP/dipole")
TMQMG_DATA_DIR = os.path.join(DATA_DIR, "tmQMg/data")

# PFP記述子（Part1 + Part2）
PFP_DESCRIPTOR_PATHS = [
    os.path.join(DATA_DIR, "tmQM_dipole/tmQMg_metal_part1.npz"),
    os.path.join(DATA_DIR, "tmQM_dipole/tmQMg_metal_part2.npz"),
]

# 結合次数データ
BOND_ORDER_FILE = os.path.join(DATA_DIR, "tmQM_dipole/bond_orders_tmqm.pkl")

# XYZファイルと参照値
XYZ_DIR = os.path.join(TMQMG_DATA_DIR, "xyz")
CSV_PATH = os.path.join(TMQMG_DATA_DIR, "tmQMg_properties_and_targets.csv")
SPLIT_PATH = os.path.join(TMQMG_DATA_DIR, "split_ids.json")

# ターゲット物性
TARGET_COLUMN = "tzvp_dipole_moment"
TARGET_NAME = "Dipole Moment"
TARGET_UNIT = "Debye"

# 出力ディレクトリ
OUTPUT_DIR_BASELINE = os.path.join(TMQMG_BASE_DIR, "graphs_baseline")
OUTPUT_DIR_PFP = os.path.join(TMQMG_BASE_DIR, "graphs_pfp")

os.makedirs(OUTPUT_DIR_BASELINE, exist_ok=True)
os.makedirs(OUTPUT_DIR_PFP, exist_ok=True)

print("=" * 60)
print(f"tmQMg {TARGET_NAME}用グラフ作成")
print("EGNN-PFP+BO 金属錯体拡張版")
print("=" * 60)
print(f"\n作業ディレクトリ: {TMQMG_BASE_DIR}")
print(f"ターゲット: {TARGET_COLUMN} ({TARGET_UNIT})")


def read_xyz_file(xyz_path):
    """XYZファイルから原子座標を読み取る"""
    try:
        with open(xyz_path, 'r') as f:
            lines = f.readlines()
        n_atoms = int(lines[0].strip())
        atoms = []
        positions = []
        for i in range(2, 2 + n_atoms):
            parts = lines[i].split()
            if len(parts) < 4:
                continue
            atoms.append(parts[0])
            positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
        return atoms, np.array(positions)
    except Exception as e:
        print(f"Error reading {xyz_path}: {e}")
        return None, None


def load_target_reference(csv_path):
    """CSVからターゲット物性の参照値を読み込む"""
    try:
        df = pd.read_csv(csv_path)
        print(f"  カラム数: {len(df.columns)}")

        if TARGET_COLUMN not in df.columns:
            print(f"  警告: '{TARGET_COLUMN}'カラムが見つかりません")
            return {}

        target_dict = {}
        for _, row in df.iterrows():
            mol_id = row['id']
            target_val = row[TARGET_COLUMN]
            if pd.isna(mol_id) or pd.isna(target_val):
                continue
            target_dict[mol_id] = target_val
            target_dict[f"{mol_id}.xyz"] = target_val

        print(f"  {len(df)} 分子の{TARGET_NAME}参照値を読み込みました")
        vals = df[TARGET_COLUMN].dropna()
        print(f"  {TARGET_NAME}範囲: {vals.min():.4f} - {vals.max():.4f} {TARGET_UNIT}")
        return target_dict

    except Exception as e:
        print(f"  参照値の読み込みエラー: {e}")
        import traceback
        traceback.print_exc()
        return {}


def create_graph_baseline(xyz_path, mol_id, target_reference, cutoff=5.0):
    """ベースライン用グラフ作成（PFPなし、BOなし）"""
    try:
        atoms, positions = read_xyz_file(xyz_path)
        if atoms is None:
            return None

        target_val = target_reference.get(mol_id) or target_reference.get(f"{mol_id}.xyz")
        if target_val is None:
            return None

        atomic_nums = np.array([ATOMIC_NUMBERS.get(atom, 1) for atom in atoms])
        n_atoms = len(atoms)
        dummy_pfp = np.zeros((n_atoms, 256))

        node_features = build_node_features(positions, atomic_nums, dummy_pfp)
        node_features = node_features[:, 256:]  # PFP部分を除去 → 5次元

        edge_index, edge_features = build_edges(positions, dummy_pfp, cutoff=cutoff)
        if len(edge_features) > 0:
            edge_features = [[ef[0]] for ef in edge_features]  # 距離のみ → 1次元

        return Data(
            x=torch.FloatTensor(node_features),
            pos=torch.FloatTensor(positions),
            edge_index=torch.LongTensor(edge_index).T if len(edge_index) > 0 else torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.FloatTensor(edge_features) if len(edge_features) > 0 else torch.zeros((0, 1)),
            y=torch.FloatTensor([target_val]),
            mol_id=mol_id
        )
    except Exception as e:
        return None


def create_graph_pfp_bo(xyz_path, pfp_descriptors, mol_id, target_reference, bond_orders, cutoff=5.0):
    """PFP+BO版グラフ作成（エッジ5次元: 距離+PFP類似度+PFP距離+combined+BO）"""
    try:
        atoms, positions = read_xyz_file(xyz_path)
        if atoms is None:
            return None

        target_val = target_reference.get(mol_id) or target_reference.get(f"{mol_id}.xyz")
        if target_val is None:
            return None

        n_atoms = len(atoms)
        if pfp_descriptors.shape[0] != n_atoms:
            return None

        atomic_nums = np.array([ATOMIC_NUMBERS.get(atom, 1) for atom in atoms])
        node_features = build_node_features(positions, atomic_nums, pfp_descriptors)  # 261次元
        edge_index, edge_features = build_edges(positions, pfp_descriptors, cutoff=cutoff)  # 4次元

        # エッジ特徴にBOを追加 → 5次元
        if len(edge_features) > 0:
            new_edge_features = []
            for idx, ef in enumerate(edge_features):
                src = edge_index[idx][0]
                dst = edge_index[idx][1]
                bo = bond_orders.get((int(src), int(dst)), 0.0) if bond_orders else 0.0
                new_edge_features.append(ef + [bo])
            edge_features = new_edge_features

        return Data(
            x=torch.FloatTensor(node_features),
            pos=torch.FloatTensor(positions),
            edge_index=torch.LongTensor(edge_index).T if len(edge_index) > 0 else torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.FloatTensor(edge_features) if len(edge_features) > 0 else torch.zeros((0, 5)),
            y=torch.FloatTensor([target_val]),
            mol_id=mol_id
        )
    except Exception as e:
        return None


def create_graphs_batch(mol_ids, descriptor_data, bond_order_data, xyz_dir, target_reference, split_name, mode="pfp"):
    """グラフデータをバッチ作成"""
    graph_data_list = []
    failed = []

    print(f"\n{split_name}セットのグラフデータ作成中（{mode}）...")
    for mol_id in tqdm(mol_ids):
        xyz_path = os.path.join(xyz_dir, f"{mol_id}.xyz")

        if not os.path.exists(xyz_path):
            failed.append(mol_id)
            continue

        if mode == "baseline":
            graph = create_graph_baseline(xyz_path, mol_id, target_reference)
        else:
            pfp_key = f"{mol_id}.xyz"
            if pfp_key not in descriptor_data:
                failed.append(mol_id)
                continue
            # BOデータ取得（mol_idはCSD refcode）
            bond_orders = bond_order_data.get(mol_id, {})
            graph = create_graph_pfp_bo(xyz_path, descriptor_data[pfp_key], mol_id, target_reference, bond_orders)

        if graph is not None:
            graph_data_list.append(graph)
        else:
            failed.append(mol_id)

    print(f"{split_name}: {len(graph_data_list)}個成功, {len(failed)}個失敗")
    if 0 < len(failed) <= 10:
        print(f"  失敗した分子例: {failed[:10]}")
    return graph_data_list


def main():
    # ===== PFP記述子ロード =====
    print("\n  PFP記述子をロード中...")
    descriptor_data = {}
    for pfp_path in PFP_DESCRIPTOR_PATHS:
        if not os.path.exists(pfp_path):
            print(f"  警告: {pfp_path} が見つかりません")
            continue
        data = np.load(pfp_path, allow_pickle=True)
        descriptor_data.update(data)
        print(f"  {os.path.basename(pfp_path)}: {len(data.keys())} molecules")
    print(f"  合計 {len(descriptor_data)} molecules")

    # ===== 結合次数データロード =====
    print("\n  結合次数データをロード中...")
    with open(BOND_ORDER_FILE, "rb") as f:
        bond_order_data = pickle.load(f)
    print(f"  {len(bond_order_data)} molecules with bond orders")

    # ===== ターゲット参照値ロード =====
    print(f"\n  {TARGET_NAME}参照値をロード中...")
    target_reference = load_target_reference(CSV_PATH)
    if not target_reference:
        print("  エラー: 参照値の読み込みに失敗しました")
        sys.exit(1)

    # ===== 層化分割をロード =====
    print("\n  層化分割をロード中...")
    with open(SPLIT_PATH, 'r') as f:
        split_ids = json.load(f)

    train_ids = split_ids['train']
    val_ids = split_ids['val']
    test_ids = split_ids['test']
    print(f"  Train: {len(train_ids)}, Val: {len(val_ids)}, Test: {len(test_ids)}")

    # ===== グラフ生成 =====
    print("\n" + "=" * 60)
    print("  グラフ生成開始")
    print("=" * 60)

    # 1. ベースライン
    print("\n【1/2】EGNNベースライン（PFPなし）")
    train_bl = create_graphs_batch(train_ids, None, None, XYZ_DIR, target_reference, "Train", "baseline")
    val_bl = create_graphs_batch(val_ids, None, None, XYZ_DIR, target_reference, "Val", "baseline")
    test_bl = create_graphs_batch(test_ids, None, None, XYZ_DIR, target_reference, "Test", "baseline")

    # 2. PFP+BO版
    print("\n【2/2】EGNN×PFP+BO")
    train_pfp = create_graphs_batch(train_ids, descriptor_data, bond_order_data, XYZ_DIR, target_reference, "Train", "pfp")
    val_pfp = create_graphs_batch(val_ids, descriptor_data, bond_order_data, XYZ_DIR, target_reference, "Val", "pfp")
    test_pfp = create_graphs_batch(test_ids, descriptor_data, bond_order_data, XYZ_DIR, target_reference, "Test", "pfp")

    # ===== 保存 =====
    print("\n  グラフデータを保存中...")

    torch.save(train_bl, os.path.join(OUTPUT_DIR_BASELINE, "train_graphs.pt"))
    torch.save(val_bl, os.path.join(OUTPUT_DIR_BASELINE, "val_graphs.pt"))
    torch.save(test_bl, os.path.join(OUTPUT_DIR_BASELINE, "test_graphs.pt"))

    torch.save(train_pfp, os.path.join(OUTPUT_DIR_PFP, "train_graphs.pt"))
    torch.save(val_pfp, os.path.join(OUTPUT_DIR_PFP, "val_graphs.pt"))
    torch.save(test_pfp, os.path.join(OUTPUT_DIR_PFP, "test_graphs.pt"))

    # ===== 統計情報 =====
    def compute_stats(graphs):
        vals = np.array([g.y.item() for g in graphs])
        return {
            'n_graphs': len(graphs),
            'target_min': float(vals.min()),
            'target_max': float(vals.max()),
            'target_mean': float(vals.mean()),
            'target_std': float(vals.std()),
        }

    for out_dir, mode, graphs_list in [
        (OUTPUT_DIR_BASELINE, "baseline", [train_bl, val_bl, test_bl]),
        (OUTPUT_DIR_PFP, "pfp_bo", [train_pfp, val_pfp, test_pfp]),
    ]:
        stats = {
            'dataset': 'tmQMg',
            'model_type': f'EGNN_{mode}',
            'target': TARGET_COLUMN,
            'target_unit': TARGET_UNIT,
            'train': compute_stats(graphs_list[0]),
            'val': compute_stats(graphs_list[1]),
            'test': compute_stats(graphs_list[2]),
        }
        with open(os.path.join(out_dir, 'dataset_stats.json'), 'w') as f:
            json.dump(stats, f, indent=2)

    # ===== サマリー =====
    print("\n" + "=" * 60)
    print(f"  tmQMg {TARGET_NAME}用グラフ作成完了!")
    print("=" * 60)
    print(f"\n【ベースライン (5D node, 1D edge)】 {OUTPUT_DIR_BASELINE}")
    print(f"  Train: {len(train_bl)}, Val: {len(val_bl)}, Test: {len(test_bl)}")
    print(f"\n【PFP+BO版 (261D node, 5D edge)】 {OUTPUT_DIR_PFP}")
    print(f"  Train: {len(train_pfp)}, Val: {len(val_pfp)}, Test: {len(test_pfp)}")

    # サンプル確認
    if train_pfp:
        s = train_pfp[0]
        print(f"\n  サンプル確認 (PFP+BO):")
        print(f"    ノード特徴: {s.x.shape} (期待: [N, 261])")
        print(f"    エッジ特徴: {s.edge_attr.shape} (期待: [E, 5])")
        print(f"    座標: {s.pos.shape}")
        print(f"    ターゲット: {s.y.item():.4f} {TARGET_UNIT}")
        if s.edge_attr.shape[0] > 0:
            bo_vals = s.edge_attr[:, -1].numpy()
            print(f"    BO統計: min={bo_vals.min():.3f}, max={bo_vals.max():.3f}, mean={bo_vals.mean():.3f}")

    if train_bl:
        s = train_bl[0]
        print(f"\n  サンプル確認 (Baseline):")
        print(f"    ノード特徴: {s.x.shape} (期待: [N, 5])")
        print(f"    エッジ特徴: {s.edge_attr.shape} (期待: [E, 1])")


if __name__ == "__main__":
    main()
