import numpy as np
import torch
from torch_geometric.data import Data
import os
from tqdm import tqdm

def read_xyz_file(xyz_path):
    """XYZファイルから原子情報を読み取り"""
    atoms = []
    positions = []
    with open(xyz_path, 'r') as f:
        lines = f.readlines()
        n_atoms = int(lines[0].strip())
        for i in range(2, 2 + n_atoms):
            parts = lines[i].strip().split()
            element = parts[0]
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            atoms.append(element)
            positions.append([x, y, z])
    return atoms, np.array(positions)


def build_node_features(positions, atomic_numbers, pfp_descriptors):
    """ノード特徴量を構築（全原子対応版）"""
    node_features = []
    center = np.mean(positions, axis=0)
    for i in range(len(positions)):
        dist_to_center = np.linalg.norm(positions[i] - center)
        distances = [np.linalg.norm(positions[i] - positions[j]) for j in range(len(positions)) if j != i]
        min_dist = np.min(distances) if distances else 0
        mean_dist = np.mean(distances) if distances else 0
        coordination = np.sum(np.array(distances) < 3.0) if distances else 0
        node_feat = np.concatenate([
            pfp_descriptors[i],
            [atomic_numbers[i]],
            [dist_to_center, min_dist, mean_dist, coordination]
        ])
        node_features.append(node_feat)
    return np.array(node_features)


def build_edges(positions, pfp_descriptors, cutoff=5.0):
    """エッジとエッジ特徴を構築（全原子対応版）"""
    edge_index = []
    edge_features = []
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            distance = np.linalg.norm(positions[i] - positions[j])
            if distance < cutoff:
                dot_product = np.dot(pfp_descriptors[i], pfp_descriptors[j])
                norm_i = np.linalg.norm(pfp_descriptors[i])
                norm_j = np.linalg.norm(pfp_descriptors[j])
                desc_similarity = dot_product / (norm_i * norm_j + 1e-8)
                desc_distance = np.linalg.norm(pfp_descriptors[i] - pfp_descriptors[j])
                edge_feat = [distance, desc_similarity, desc_distance, distance * desc_similarity]
                edge_index.extend([[i, j], [j, i]])
                edge_features.extend([edge_feat, edge_feat])
    return edge_index, edge_features


def create_graph_from_xyz_fixed(xyz_path, pfp_descriptors, target_dipole, mol_id, cutoff=5.0):
    """XYZファイルとPFP記述子からグラフデータを作成"""
    try:
        atoms, positions = read_xyz_file(xyz_path)
        if len(atoms) != pfp_descriptors.shape[0]:
            return None
        element_to_atomic_num = {
            'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9,
            'B': 5, 'P': 15, 'S': 16, 'Cl': 17
        }
        atomic_numbers = [element_to_atomic_num.get(atom, 1) for atom in atoms]
        node_features = build_node_features(positions, atomic_numbers, pfp_descriptors)
        edge_index, edge_features = build_edges(positions, pfp_descriptors, cutoff)
        return Data(
            x=torch.FloatTensor(node_features),
            pos=torch.FloatTensor(positions),
            edge_index=torch.LongTensor(edge_index).T if len(edge_index) > 0 else torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.FloatTensor(edge_features) if len(edge_features) > 0 else torch.zeros((0, 4)),
            y=torch.FloatTensor([target_dipole]),
            mol_id=mol_id
        )
    except Exception as e:
        print(f"分子 {mol_id} の処理エラー: {e}")
        return None


def create_molecular_graphs_xyz_fixed(df, descriptor_data, xyz_dir, split_name):
    """修正版グラフデータ作成（全原子対応）"""
    graph_data_list = []
    failed_molecules = []
    print(f"\n{split_name}セットのグラフデータ作成中...")
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        mol_id = row['mol_id']
        target_dipole = row['ref_mu']
        xyz_path = f"{xyz_dir}/mol_{mol_id}.xyz"
        mol_key = f"mol_{mol_id}.xyz"
        if mol_key not in descriptor_data:
            failed_molecules.append(mol_id)
            continue
        pfp_descriptors = descriptor_data[mol_key]
        if not os.path.exists(xyz_path):
            failed_molecules.append(mol_id)
            continue
        graph_data = create_graph_from_xyz_fixed(
            xyz_path=xyz_path,
            pfp_descriptors=pfp_descriptors,
            target_dipole=target_dipole,
            mol_id=mol_id
        )
        if graph_data is not None:
            graph_data_list.append(graph_data)
        else:
            failed_molecules.append(mol_id)
    print(f"{split_name}: {len(graph_data_list)}個成功, {len(failed_molecules)}個失敗")
    return graph_data_list


def debug_molecular_mismatch_fixed(df, descriptor_data, xyz_dir, num_samples=5):
    """修正版での動作確認"""
    print("=== 修正版での動作確認 ===")
    success_count = 0
    for idx, row in df.head(num_samples).iterrows():
        mol_id = row['mol_id']
        mol_key = f"mol_{mol_id}.xyz"
        xyz_path = f"{xyz_dir}/mol_{mol_id}.xyz"
        if mol_key in descriptor_data and os.path.exists(xyz_path):
            pfp_desc = descriptor_data[mol_key]
            atoms, positions = read_xyz_file(xyz_path)
            print(f"分子ID {mol_id}: XYZ原子数={len(atoms)}, PFP={pfp_desc.shape[0]}")
            if len(atoms) == pfp_desc.shape[0]:
                success_count += 1
                print("✅ 一致")
            else:
                print("❌ 不一致")
    print(f"一致率: {success_count}/{num_samples}")
    return success_count == num_samples

def build_edges_fully_connected(positions, pfp_descriptors):
    """完全グラフ版: 全原子ペアにエッジを作成（カットオフなし）"""
    edge_index = []
    edge_features = []
    
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            distance = np.linalg.norm(positions[i] - positions[j])
            
            # PFP記述子の類似度計算
            dot_product = np.dot(pfp_descriptors[i], pfp_descriptors[j])
            norm_i = np.linalg.norm(pfp_descriptors[i])
            norm_j = np.linalg.norm(pfp_descriptors[j])
            desc_similarity = dot_product / (norm_i * norm_j + 1e-8)
            desc_distance = np.linalg.norm(pfp_descriptors[i] - pfp_descriptors[j])
            
            edge_feat = [distance, desc_similarity, desc_distance, distance * desc_similarity]
            
            # 双方向エッジを追加
            edge_index.extend([[i, j], [j, i]])
            edge_features.extend([edge_feat, edge_feat])
    
    return edge_index, edge_features