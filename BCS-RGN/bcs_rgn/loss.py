import torch
from torch.nn import functional as F

from .geometry import observed_log


@torch.no_grad()
def fit_log_centers(v_train, labels):
    """Compute log coordinates of the two Log-Euclidean means on training data."""
    if labels.shape != (len(v_train),) or labels.unique().tolist() != [0, 1]:
        raise ValueError(
            "Expected one label per training sample with both 0 and 1 present"
        )
    logs = observed_log(v_train)
    return torch.stack([logs[labels == c].mean(dim=0) for c in (0, 1)])


def joint_loss(logits, rm_logs, labels, log_centers, alpha=0.01):
    """Cross-entropy plus the mean unsquared distance for the true class."""
    rows = torch.arange(len(labels), device=labels.device)
    delta = rm_logs[rows, labels] - log_centers[labels]
    distance = torch.linalg.matrix_norm(delta, ord="fro")
    return F.cross_entropy(logits, labels) + alpha * distance.mean()
