import torch
from bcs_rgn.model import hermitian

class HermitianLog(torch.autograd.Function):
    """Principal HPD logarithm; analytic first-order Frechet derivative.
    Complex128 eigendecomposition; no inverse eigenvalue-gap gradient of eigenvectors.
    No eigenvalue clipping or additional diagonal loading. Nonpositive inputs fail.
    """

    @staticmethod
    def forward(ctx, x):
        x = hermitian(x)
        lam, u = torch.linalg.eigh(x)
        if not torch.isfinite(lam).all() or (lam <= 0).any():
            raise FloatingPointError(f'Invalid HPD eigenvalues, min={float(lam.min())}')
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
