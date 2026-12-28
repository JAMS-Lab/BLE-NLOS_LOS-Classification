import math

import torch
from torch import nn

EPS0 = 1e-6


def hermitian(x):
    return (x + x.mH) * 0.5


def observed_log(v):
    """Logarithm of the diagonally loaded, uncentered second moment."""
    v = v.to(torch.complex128)
    d, s = v.shape[-2:]
    r = hermitian(v @ v.mH / s) + EPS0 * torch.eye(d, device=v.device, dtype=v.dtype)
    return matrix_log(r)


class HermitianVectorize(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.register_buffer(
            "upper", torch.triu_indices(d, d, offset=1), persistent=False
        )

    def forward(self, r):
        u = r[..., self.upper[0], self.upper[1]]
        return torch.cat(
            (
                r.diagonal(dim1=-2, dim2=-1).real,
                math.sqrt(2) * u.real,
                math.sqrt(2) * u.imag,
            ),
            dim=-1,
        )


class HermitianLog(torch.autograd.Function):
    """Principal HPD logarithm with an analytic first-order Fréchet derivative."""

    @staticmethod
    def forward(ctx, x):
        x = hermitian(x)
        lam, u = torch.linalg.eigh(x)
        if not torch.isfinite(lam).all() or (lam <= 0).any():
            raise FloatingPointError(f"Invalid HPD eigenvalues, min={float(lam.min())}")
        ctx.save_for_backward(lam, u)
        return hermitian(u * lam.log().unsqueeze(-2) @ u.mH)

    @staticmethod
    def backward(ctx, g):
        lam, u = ctx.saved_tensors
        a, b = (lam.unsqueeze(-1), lam.unsqueeze(-2))
        hi, lo = (torch.maximum(a, b), torch.minimum(a, b))
        diff = hi - lo
        equal = diff == 0
        safe = torch.where(equal, torch.ones_like(diff), diff)
        near = diff <= lo * 0.5
        ratio = torch.where(near, diff / lo, torch.zeros_like(diff))
        numerator = torch.where(near, torch.log1p(ratio), hi.log() - lo.log())
        divided = torch.where(equal, lo.reciprocal(), numerator / safe)
        grad = hermitian(u @ (divided * (u.mH @ hermitian(g) @ u)) @ u.mH)
        return grad


def matrix_log(x):
    return HermitianLog.apply(x.to(torch.complex128))
