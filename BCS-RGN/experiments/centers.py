from __future__ import annotations
from experiments.io_utils import require
import numpy as np
import torch
from experiments import selection as t
j, d = (t.j, t.d)

@torch.no_grad()
def exp_h(s):
    lam, u = torch.linalg.eigh((s + s.mH) * 0.5)
    return u * lam.exp().unsqueeze(-2) @ u.mH

def fit_centers(logs, y):
    """Fit centers using the training split only."""
    require(set(np.unique(y)) == {0, 1}, 'Both Train classes required')
    lc = torch.stack([logs[torch.from_numpy(y == k)].mean(0) for k in (0, 1)])
    centers = exp_h(lc).detach().cpu()
    return centers
