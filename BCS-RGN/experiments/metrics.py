from __future__ import annotations
from experiments.io_utils import require
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, f1_score


def softmax_positive(logits):
    a = np.asarray(logits, dtype=np.float64)
    require(a.ndim == 2 and a.shape[1] == 2 and np.isfinite(a).all(), 'Invalid logits')
    return torch.softmax(torch.from_numpy(a), dim=1)[:, 1].numpy()

def probability_metrics(y, p, score=None):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    require(y.shape == p.shape and set(y) == {0, 1} and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), 'Invalid labels/probabilities')
    pred = p >= 0.5
    tn = int(((y == 0) & ~pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    tp = int(((y == 1) & pred).sum())
    lr, nr = (tn / (tn + fp), tp / (tp + fn))
    q = np.clip(p, 1e-15, 1 - 1e-15)
    return dict(n=len(y), ba=(lr + nr) / 2, auc=float(roc_auc_score(y, p if score is None else score)), accuracy=(tn + tp) / len(y), los_recall=lr, nlos_recall=nr, nlos_f1=float(f1_score(y, pred, zero_division=0)), bce=float(-np.mean(y * np.log(q) + (1 - y) * np.log1p(-q))), brier=float(np.mean((p - y) ** 2)), tn=tn, fp=fp, fn=fn, tp=tp, coverage=1.0)
