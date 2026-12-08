#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
tmQMg Gibbs Energy Correction予測 - EGNN×PFP+BO
Pooling: mean（intensive量）
"""

import os
# Data, descriptors, graphs and outputs live under EGNN_PFP_DATA_DIR (default: <repository>/data).
# Relative paths below follow the layout used on our cluster; adjust them to your copies of the data.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DATA_DIR = os.environ.get("EGNN_PFP_DATA_DIR", os.path.join(REPO_ROOT, "data"))

import torch, torch.nn as nn, torch.optim as optim
from torch_geometric.data import DataLoader
from torch_geometric.nn import MessagePassing
from torch_scatter import scatter
import numpy as np, matplotlib.pyplot as plt
from tqdm import tqdm
import os, json, math
from datetime import datetime
from sklearn.metrics import r2_score

HARTREE_TO_EV = 27.2114


class EGNNLayerWithEdgeFeatures(MessagePassing):
    def __init__(self, hidden_dim, edge_dim):
        super().__init__(aggr='add')
        self.hidden_dim = hidden_dim; self.edge_dim = edge_dim
        self.message_mlp = nn.Sequential(nn.Linear(hidden_dim * 2 + 1 + edge_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU())
        self.coord_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1), nn.Tanh())
        self.edge_inference = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid())
        self.node_mlp = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, h, edge_index, edge_attr, pos):
        h_upd, coord_upd = self.propagate(edge_index, h=h, edge_attr=edge_attr, pos=pos)
        return h + h_upd, pos  # coord update OFF

    def message(self, h_i, h_j, edge_attr, pos_i, pos_j):
        dist_sq = torch.sum((pos_i - pos_j) ** 2, dim=-1, keepdim=True)
        msg = self.message_mlp(torch.cat([h_i, h_j, dist_sq, edge_attr], dim=-1))
        return msg * self.edge_inference(msg)

    def propagate(self, edge_index, h, edge_attr, pos):
        out = super().propagate(edge_index, h=h, edge_attr=edge_attr, pos=pos)
        row, col = edge_index; rel = pos[row] - pos[col]
        dist_sq = torch.sum(rel ** 2, dim=-1, keepdim=True)
        msg = self.message_mlp(torch.cat([h[row], h[col], dist_sq, edge_attr], dim=-1))
        coord_upd = scatter(rel * self.coord_mlp(msg), row, dim=0, dim_size=pos.size(0), reduce='add')
        count = scatter(torch.ones(edge_index.size(1), 1, device=pos.device), row, dim=0, dim_size=pos.size(0), reduce='add')
        return out, coord_upd / (count + 1e-8)

    def aggregate(self, inputs, index, ptr=None, dim_size=None):
        out = scatter(inputs, index, dim=0, dim_size=dim_size, reduce='add')
        count = scatter(torch.ones(inputs.size(0), 1, device=inputs.device), index, dim=0, dim_size=dim_size, reduce='add')
        return out / (count + 1e-8)

    def update(self, aggr_out, h): return self.node_mlp(torch.cat([h, aggr_out], dim=-1))


class EGNN_PFP_GIBBS(nn.Module):
    def __init__(self, input_dim=261, hidden_dim=128, edge_dim=5, num_layers=7):
        super().__init__()
        self.node_encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.edge_encoder = nn.Sequential(nn.Linear(edge_dim, hidden_dim // 4), nn.SiLU(), nn.Linear(hidden_dim // 4, hidden_dim // 4))
        self.egnn_layers = nn.ModuleList([EGNNLayerWithEdgeFeatures(hidden_dim=hidden_dim, edge_dim=hidden_dim // 4) for _ in range(num_layers)])
        self.node_dec = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.graph_dec = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, batch):
        h = self.node_encoder(batch.x); edge_feat = self.edge_encoder(batch.edge_attr); pos = batch.pos
        for layer in self.egnn_layers: h, pos = layer(h, batch.edge_index, edge_feat, pos)
        h = self.node_dec(h)
        graph_emb = scatter(h, batch.batch, dim=0, reduce='mean')
        return {'gibbs': self.graph_dec(graph_emb)}


class CosineAnnealingScheduler:
    def __init__(self, optimizer, max_epochs, eta_min=1e-7):
        self.optimizer = optimizer; self.max_epochs = max_epochs
        self.eta_min = eta_min; self.base_lr = optimizer.param_groups[0]['lr']; self.epoch = 0
    def step(self):
        lr = self.eta_min + (self.base_lr - self.eta_min) * 0.5 * (1 + math.cos(math.pi * self.epoch / self.max_epochs))
        for pg in self.optimizer.param_groups: pg['lr'] = lr
        self.epoch += 1; return lr


def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss, total_mae, n = 0, 0, 0
    for batch in tqdm(dataloader, desc="Training", leave=False):
        batch = batch.to(device); optimizer.zero_grad()
        pred = model(batch)['gibbs'].view(-1); true = batch.y.view(-1)
        loss = nn.MSELoss()(pred, true); mae = torch.mean(torch.abs(pred - true))
        loss.backward(); optimizer.step()
        total_loss += loss.item(); total_mae += mae.item(); n += 1
    return total_loss / n, total_mae / n


def validate_epoch(model, dataloader, device):
    model.eval()
    total_mae, n, all_preds, all_targets = 0, 0, [], []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation", leave=False):
            batch = batch.to(device)
            pred = model(batch)['gibbs'].view(-1); true = batch.y.view(-1)
            total_mae += torch.mean(torch.abs(pred - true)).item(); n += 1
            all_preds.append(pred.cpu().numpy()); all_targets.append(true.cpu().numpy())
    return total_mae / n, np.concatenate(all_preds), np.concatenate(all_targets)


def main():
    TMQMG_DIR = os.path.join(DATA_DIR, "tmQMg_EGNN-PFP/gibbs_energy_correction")
    GRAPH_DIR = os.path.join(TMQMG_DIR, "graphs_pfp")
    OUTPUT_DIR = os.path.join(TMQMG_DIR, "training_pfp_coordOFF_richdec_bs96")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(16)
    print("=" * 70)
    print(f"tmQMg Gibbs Energy Correction予測 - EGNN×PFP+BO  Device: {device}")
    print("=" * 70)

    train_graphs = torch.load(os.path.join(GRAPH_DIR, "train_graphs.pt"), weights_only=False)
    val_graphs   = torch.load(os.path.join(GRAPH_DIR, "val_graphs.pt"),   weights_only=False)
    test_graphs  = torch.load(os.path.join(GRAPH_DIR, "test_graphs.pt"),  weights_only=False)
    print(f"  Train: {len(train_graphs):,}, Val: {len(val_graphs):,}, Test: {len(test_graphs):,}")

    batch_size = 96
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True,  num_workers=4)
    val_loader   = DataLoader(val_graphs,   batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader  = DataLoader(test_graphs,  batch_size=batch_size, shuffle=False, num_workers=4)

    model = EGNN_PFP_GIBBS(input_dim=261, hidden_dim=128, edge_dim=5, num_layers=7).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {num_params:,}, Pooling: mean")

    optimizer = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-16)
    num_epochs = 500
    scheduler = CosineAnnealingScheduler(optimizer, max_epochs=num_epochs, eta_min=1e-7)

    best_val_mae = float('inf')
    history = {'train_losses': [], 'train_maes': [], 'val_maes': [], 'learning_rates': []}
    checkpoint = None

    for epoch in range(num_epochs):
        print(f"  Epoch {epoch+1}/{num_epochs}")
        train_loss, train_mae = train_epoch(model, train_loader, optimizer, device)
        val_mae, val_preds, val_targets = validate_epoch(model, val_loader, device)
        current_lr = scheduler.step()
        history['train_losses'].append(train_loss); history['train_maes'].append(train_mae)
        history['val_maes'].append(val_mae); history['learning_rates'].append(current_lr)
        print(f"  Train MAE={train_mae:.4f}, Val MAE={val_mae:.6f} Hartree ({val_mae * 27.2114:.4f} eV), LR={current_lr:.2e}")
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            checkpoint = {'epoch': epoch + 1, 'model_state_dict': model.state_dict(),
                           'optimizer_state_dict': optimizer.state_dict(),
                           'train_loss': train_loss, 'train_mae': train_mae, 'val_mae': val_mae,
                           'history': history, 'model_type': 'egnn_pfp_bo_richdec_tmqmg_gibbs_energy_correction'}
            torch.save(checkpoint, os.path.join(OUTPUT_DIR, 'best_pfp_model.pth'))
            print(f"  New best: {best_val_mae:.4f} Hartree")
        if (epoch + 1) % 50 == 0:
            torch.save(checkpoint, os.path.join(OUTPUT_DIR, f'checkpoint_epoch_{epoch+1}.pth'))
        print()

    print("\n  Final Test Evaluation")
    best_ckpt = torch.load(os.path.join(OUTPUT_DIR, 'best_pfp_model.pth'))
    model.load_state_dict(best_ckpt['model_state_dict'])
    test_mae, test_preds, test_targets = validate_epoch(model, test_loader, device)
    r2 = r2_score(test_targets, test_preds)
    print(f"  Test MAE: {test_mae:.4f} Hartree, R²: {r2:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].plot(history['train_maes'], label='Train MAE'); axes[0].plot(history['val_maes'], label='Val MAE')
    axes[0].set_title('Training History - Gibbs Energy Correction'); axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('MAE (Hartree)'); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].scatter(test_targets, test_preds, s=8, alpha=0.4, edgecolors='none')
    min_v, max_v = min(test_targets.min(), test_preds.min()), max(test_targets.max(), test_preds.max())
    axes[1].plot([min_v, max_v], [min_v, max_v], 'r--', lw=2)
    axes[1].set_xlabel('True (Hartree)'); axes[1].set_ylabel('Predicted (Hartree)')
    axes[1].set_title(f'Test MAE={test_mae:.4f}, R²={r2:.4f}'); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_history_pfp.png'), dpi=200); plt.close()

    stats = {'dataset': 'tmQMg', 'target': 'gibbs_energy_correction', 'target_unit': 'Hartree',
              'model_version': 'egnn_pfp_bo_richdec', 'pooling': 'mean',
              'training': {'best_val_mae': float(best_val_mae), 'test_mae': float(test_mae), 'r2': float(r2),
                           'epochs_trained': num_epochs, 'num_parameters': num_params},
              'model_config': {'input_features': '261-dim', 'edge_features': '5-dim', 'hidden_dim': 128, 'num_layers': 7},
              'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    with open(os.path.join(OUTPUT_DIR, 'training_stats_pfp.json'), 'w') as f: json.dump(stats, f, indent=2)
    print(f"  Best Val MAE: {best_val_mae:.4f} Hartree")
    print(f"  Test MAE:     {test_mae:.4f} Hartree  R²: {r2:.4f}")


if __name__ == "__main__":
    main()
