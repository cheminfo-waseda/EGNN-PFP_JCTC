#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
tmQMg HOMO-LUMO ギャップ予測 - EGNN Baseline (richdec, PFPなし)
EGNN原著論文準拠（PFPなし、原子タイプのみ）+ 2段デコーダ(node_dec -> pool -> graph_dec)
Pooling: mean
batch_size=96
"""

import os
# Data, descriptors, graphs and outputs live under EGNN_PFP_DATA_DIR (default: <repository>/data).
# Relative paths below follow the layout used on our cluster; adjust them to your copies of the data.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DATA_DIR = os.environ.get("EGNN_PFP_DATA_DIR", os.path.join(REPO_ROOT, "data"))

import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import DataLoader
from torch_geometric.nn import MessagePassing
from torch_scatter import scatter
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import json
from datetime import datetime
import math
from sklearn.metrics import r2_score

HARTREE_TO_EV = 27.2114


class EGNNLayerBaseline(MessagePassing):
    def __init__(self, hidden_dim):
        super().__init__(aggr='add')
        self.hidden_dim = hidden_dim
        self.message_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1 + 1, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU()
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1), nn.Tanh()
        )
        self.edge_inference = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid())
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, h, edge_index, edge_attr, pos):
        h_updated, coord_update = self.propagate(edge_index, h=h, edge_attr=edge_attr, pos=pos)
        return h + h_updated, pos  # coord update OFF

    def message(self, h_i, h_j, edge_attr, pos_i, pos_j):
        dist_sq = torch.sum((pos_i - pos_j) ** 2, dim=-1, keepdim=True)
        msg = self.message_mlp(torch.cat([h_i, h_j, dist_sq, edge_attr], dim=-1))
        return msg * self.edge_inference(msg)

    def propagate(self, edge_index, h, edge_attr, pos):
        out = super().propagate(edge_index, h=h, edge_attr=edge_attr, pos=pos)
        row, col = edge_index
        rel = pos[row] - pos[col]
        dist_sq = torch.sum(rel ** 2, dim=-1, keepdim=True)
        msg = self.message_mlp(torch.cat([h[row], h[col], dist_sq, edge_attr], dim=-1))
        coord_upd = scatter(rel * self.coord_mlp(msg), row, dim=0, dim_size=pos.size(0), reduce='add')
        count = scatter(torch.ones(edge_index.size(1), 1, device=pos.device), row, dim=0, dim_size=pos.size(0), reduce='add')
        return out, coord_upd / (count + 1e-8)

    def aggregate(self, inputs, index, ptr=None, dim_size=None):
        out = scatter(inputs, index, dim=0, dim_size=dim_size, reduce='add')
        count = scatter(torch.ones(inputs.size(0), 1, device=inputs.device), index, dim=0, dim_size=dim_size, reduce='add')
        return out / (count + 1e-8)

    def update(self, aggr_out, h):
        return self.node_mlp(torch.cat([h, aggr_out], dim=-1))


class EGNN_Baseline_richdec_HomoLumoGap(nn.Module):
    """EGNN Baseline (richdec) - HOMO-LUMO ギャップ予測用（PFPなし）
    入力: 5次元, Pooling: mean, 2段デコーダ(node_dec -> pool -> graph_dec)"""
    def __init__(self, input_dim=5, hidden_dim=128, num_layers=7):
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.egnn_layers = nn.ModuleList([EGNNLayerBaseline(hidden_dim=hidden_dim) for _ in range(num_layers)])
        self.node_dec = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.graph_dec = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, batch):
        h = self.node_encoder(batch.x)
        pos = batch.pos
        for layer in self.egnn_layers:
            h, pos = layer(h, batch.edge_index, batch.edge_attr, pos)
        h = self.node_dec(h)
        graph_embedding = scatter(h, batch.batch, dim=0, reduce='mean')
        return {'gap': self.graph_dec(graph_embedding), 'node_embeddings': h, 'updated_positions': pos}


class CosineAnnealingScheduler:
    def __init__(self, optimizer, max_epochs, eta_min=1e-7):
        self.optimizer = optimizer; self.max_epochs = max_epochs
        self.eta_min = eta_min; self.base_lr = optimizer.param_groups[0]['lr']; self.epoch = 0

    def step(self):
        progress = self.epoch / self.max_epochs
        lr = self.eta_min + (self.base_lr - self.eta_min) * 0.5 * (1 + math.cos(math.pi * progress))
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        self.epoch += 1
        return lr


def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss, total_mae, num_batches = 0, 0, 0
    for batch in tqdm(dataloader, desc="Training", leave=False):
        batch = batch.to(device); optimizer.zero_grad()
        outputs = model(batch)
        pred = outputs['gap'].view(-1); true = batch.y.view(-1)
        loss = nn.MSELoss()(pred, true); mae = torch.mean(torch.abs(pred - true))
        loss.backward(); optimizer.step()
        total_loss += loss.item(); total_mae += mae.item(); num_batches += 1
    return total_loss / num_batches, total_mae / num_batches


def validate_epoch(model, dataloader, device):
    model.eval()
    total_mae, num_batches = 0, 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation", leave=False):
            batch = batch.to(device)
            outputs = model(batch)
            pred = outputs['gap'].view(-1); true = batch.y.view(-1)
            total_mae += torch.mean(torch.abs(pred - true)).item(); num_batches += 1
            all_preds.append(pred.cpu().numpy()); all_targets.append(true.cpu().numpy())
    return total_mae / num_batches, np.concatenate(all_preds), np.concatenate(all_targets)


def plot_predictions(predictions, targets, epoch, mae, output_dir, split_name="Val"):
    plt.figure(figsize=(10, 10))
    plt.scatter(targets, predictions, alpha=0.4, s=15, edgecolors='none')
    min_val = min(targets.min(), predictions.min()); max_val = max(targets.max(), predictions.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2.5, label='Perfect')
    r2 = r2_score(targets, predictions)
    textstr = f'EGNN Baseline richdec (tmQMg)\nEpoch: {epoch}\n{split_name} MAE: {mae:.6f} Hartree\nR²: {r2:.4f}'
    props = dict(boxstyle='round', facecolor='lightcoral', alpha=0.8)
    plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=14, verticalalignment='top', bbox=props)
    plt.xlabel('True HOMO-LUMO ギャップ (Hartree)', fontsize=14, fontweight='bold')
    plt.ylabel('Predicted HOMO-LUMO ギャップ (Hartree)', fontsize=14, fontweight='bold')
    plt.title(f'EGNN Baseline richdec - {split_name} - Epoch {epoch}', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'baseline_richdec_predictions_{split_name.lower()}_epoch_{epoch}.png'), dpi=200)
    plt.close()


def main():
    TMQMG_DIR = os.path.join(DATA_DIR, "tmQMg_EGNN-PFP/homo_lumo_gap")
    GRAPH_DIR = os.path.join(TMQMG_DIR, "graphs_baseline")
    OUTPUT_DIR = os.path.join(TMQMG_DIR, "training_baseline_coordOFF_richdec_bs96")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(16)

    print("=" * 70)
    print("tmQMg HOMO-LUMO ギャップ予測 - EGNN Baseline richdec（PFPなし, batch=96）")
    print("=" * 70)
    print(f"Device: {device}")

    print("\n  データ読み込み中...")
    train_graphs = torch.load(os.path.join(GRAPH_DIR, "train_graphs.pt"), weights_only=False)
    val_graphs   = torch.load(os.path.join(GRAPH_DIR, "val_graphs.pt"),   weights_only=False)
    test_graphs  = torch.load(os.path.join(GRAPH_DIR, "test_graphs.pt"),  weights_only=False)
    print(f"  Train: {len(train_graphs):,}, Val: {len(val_graphs):,}, Test: {len(test_graphs):,}")

    batch_size = 96
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader   = DataLoader(val_graphs,   batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader  = DataLoader(test_graphs,  batch_size=batch_size, shuffle=False, num_workers=4)

    model = EGNN_Baseline_richdec_HomoLumoGap(input_dim=5, hidden_dim=128, num_layers=7).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Parameters: {num_params:,}")

    initial_lr = 5e-4
    optimizer = optim.Adam(model.parameters(), lr=initial_lr, weight_decay=1e-16)
    num_epochs = 500
    scheduler = CosineAnnealingScheduler(optimizer, max_epochs=num_epochs, eta_min=1e-7)

    print(f"\n  Input: 5-dim, Edge: 1-dim, Pooling: mean, Decoder: richdec(2-stage), Batch: {batch_size}, Epochs: {num_epochs}")

    best_val_mae = float('inf')
    history = {'train_losses': [], 'train_maes': [], 'val_maes': [], 'learning_rates': []}

    for epoch in range(num_epochs):
        print(f"  Epoch {epoch+1}/{num_epochs}")
        print("-" * 70)
        train_loss, train_mae = train_epoch(model, train_loader, optimizer, device)
        val_mae, val_preds, val_targets = validate_epoch(model, val_loader, device)
        current_lr = scheduler.step()

        history['train_losses'].append(train_loss); history['train_maes'].append(train_mae)
        history['val_maes'].append(val_mae); history['learning_rates'].append(current_lr)

        print(f"  Train: Loss={train_loss:.6f}, MAE={train_mae:.6f} Hartree")
        print(f"  Val:   MAE={val_mae:.6f} Hartree  |  LR={current_lr:.6f}")

        if val_mae < best_val_mae:
            improvement = best_val_mae - val_mae
            best_val_mae = val_mae
            checkpoint = {
                'epoch': epoch + 1, 'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss, 'train_mae': train_mae, 'val_mae': val_mae,
                'history': history, 'model_type': 'egnn_baseline_richdec_bs96_tmqmg_homo_lumo_gap'
            }
            torch.save(checkpoint, os.path.join(OUTPUT_DIR, 'best_baseline_model.pth'))
            if epoch == 0:
                print(f"  Initial best: {val_mae:.6f} Hartree")
            else:
                print(f"  New best! Improved by {improvement:.6f} Hartree")
            if (epoch + 1) % 50 == 0:
                plot_predictions(val_preds, val_targets, epoch + 1, val_mae, OUTPUT_DIR, "Val")

        if (epoch + 1) % 50 == 0:
            torch.save(checkpoint, os.path.join(OUTPUT_DIR, f'checkpoint_epoch_{epoch+1}.pth'))
            print(f"  Checkpoint saved")
        print()

    print("\n" + "=" * 70)
    print("  Final Test Evaluation")
    best_checkpoint = torch.load(os.path.join(OUTPUT_DIR, 'best_baseline_model.pth'))
    model.load_state_dict(best_checkpoint['model_state_dict'])
    test_mae, test_preds, test_targets = validate_epoch(model, test_loader, device)
    print(f"\nTest MAE: {test_mae:.6f} Hartree")
    plot_predictions(test_preds, test_targets, best_checkpoint['epoch'], test_mae, OUTPUT_DIR, "Test")

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes[0,0].plot(history['train_maes'], label='Train MAE'); axes[0,0].plot(history['val_maes'], label='Val MAE')
    axes[0,0].set_xlabel('Epoch'); axes[0,0].set_ylabel('MAE (Hartree)'); axes[0,0].set_title('Baseline richdec (HOMO-LUMO ギャップ)'); axes[0,0].legend(); axes[0,0].grid(True, alpha=0.3)
    axes[0,1].plot(history['train_losses'], color='orange'); axes[0,1].set_xlabel('Epoch'); axes[0,1].set_ylabel('Loss'); axes[0,1].set_title('Training Loss'); axes[0,1].grid(True, alpha=0.3)
    axes[1,0].plot(history['learning_rates'], color='green'); axes[1,0].set_yscale('log'); axes[1,0].set_xlabel('Epoch'); axes[1,0].set_ylabel('LR'); axes[1,0].set_title('LR Schedule'); axes[1,0].grid(True, alpha=0.3)
    axes[1,1].scatter(test_targets, test_preds, alpha=0.4, s=15, edgecolors='none')
    min_v, max_v = min(test_targets.min(), test_preds.min()), max(test_targets.max(), test_preds.max())
    axes[1,1].plot([min_v, max_v], [min_v, max_v], 'r--', lw=2)
    r2 = r2_score(test_targets, test_preds)
    axes[1,1].set_xlabel('True (Hartree)'); axes[1,1].set_ylabel('Predicted (Hartree)')
    axes[1,1].set_title(f'Test (MAE: {test_mae:.6f} Hartree, R²: {r2:.4f})'); axes[1,1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_history_baseline_richdec.png'), dpi=200)
    plt.close()

    stats = {
        'dataset': 'tmQMg', 'target': 'tzvp_homo_lumo_gap', 'target_unit': 'Hartree',
        'model_version': 'egnn_baseline_richdec_bs96',
        'training': {'best_val_mae': float(best_val_mae), 'test_mae': float(test_mae),
                     'epochs_trained': num_epochs, 'num_parameters': num_params},
        'model_config': {'input_features': '5-dim', 'edge_features': '1-dim', 'hidden_dim': 128, 'num_layers': 7,
                         'pooling': 'mean', 'decoder': 'richdec_2stage', 'batch_size': batch_size},
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    with open(os.path.join(OUTPUT_DIR, 'training_stats_baseline.json'), 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"\n  Baseline richdec Training Complete!")
    print(f"  Best Val MAE: {best_val_mae:.6f} Hartree")
    print(f"  Test MAE:     {test_mae:.6f} Hartree")


if __name__ == "__main__":
    main()
