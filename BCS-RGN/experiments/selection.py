from __future__ import annotations
from experiments.io_utils import require
import torch
from experiments import joint_init as j
d = j.d
BA_TOL = 0.005

def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)

def select_s3(rows):
    require(bool(rows), 'Empty history')
    threshold = max(row['val_ba'] for row in rows) - BA_TOL - 1e-12
    candidates = (row for row in rows if row['val_ba'] >= threshold)
    return min(candidates, key=lambda row: (row['val_matched_le'], -row['val_ba'], row['epoch']))

def grad_norm(module):
    grads = [p.grad for p in module.parameters() if p.requires_grad]
    require(bool(grads) and all((g is not None for g in grads)), 'Disconnected parameter')
    return float(torch.stack([torch.linalg.vector_norm(g.detach()).double() for g in grads]).norm())
