import math

import torch
from torch import nn
from torch.nn import functional as F

from .features import D, S
from .geometry import EPS0, HermitianVectorize, hermitian, matrix_log, observed_log


class ComplexConv2d(nn.Module):
    """Complex cross-correlation using a block real kernel, with one complex bias.
    [Wr,-Wi; Wi,Wr] implements the coupled complex convolution exactly.
    """

    def __init__(self, cin, cout, kernel):
        super().__init__()
        kh, kw = (kernel, kernel) if isinstance(kernel, int) else kernel
        self.padding = (kh // 2, kw // 2)
        self.wr = nn.Parameter(torch.empty(cout, cin, kh, kw))
        self.wi = nn.Parameter(torch.empty_like(self.wr))
        self.br = nn.Parameter(torch.zeros(cout))
        self.bi = nn.Parameter(torch.zeros(cout))
        bound = math.sqrt(3.0 / (2 * cin * kh * kw))
        nn.init.uniform_(self.wr, -bound, bound)
        nn.init.uniform_(self.wi, -bound, bound)

    def forward(self, z):
        kernel = torch.cat(
            (
                torch.cat((self.wr, -self.wi), dim=1),
                torch.cat((self.wi, self.wr), dim=1),
            ),
            dim=0,
        )
        bias = torch.cat((self.br, self.bi))
        out = F.conv2d(
            torch.cat((z.real, z.imag), dim=1), kernel, bias, padding=self.padding
        )
        r, i = out.chunk(2, dim=1)
        return torch.complex(r, i)


class ComplexBatchNorm2d(nn.Module):
    """Joint 2x2 real/imag whitening per complex channel.
    Three symmetric affine scale parameters and two biases per channel.
    Running covariance uses population moments (same definition as training).
    Analytic 2x2 inverse square root avoids eigenvector-gradient singularities.
    """

    def __init__(self, c, eps=1e-05, momentum=0.1):
        super().__init__()
        self.eps, self.momentum = (eps, momentum)
        self.grr = nn.Parameter(torch.full((c,), 1 / math.sqrt(2)))
        self.gii = nn.Parameter(torch.full((c,), 1 / math.sqrt(2)))
        self.gri = nn.Parameter(torch.zeros(c))
        self.br = nn.Parameter(torch.zeros(c))
        self.bi = nn.Parameter(torch.zeros(c))
        self.register_buffer("running_mean", torch.zeros(2, c))
        self.register_buffer(
            "running_cov", torch.stack((torch.ones(c), torch.ones(c), torch.zeros(c)))
        )
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

    @staticmethod
    def bc(v):
        return v[None, :, None, None]

    def forward(self, z):
        r, i = (z.real, z.imag)
        bc = self.bc
        if self.training:
            mr, mi = (r.mean((0, 2, 3)), i.mean((0, 2, 3)))
            r, i = (r - bc(mr), i - bc(mi))
            vr, vi, co = (
                r.square().mean((0, 2, 3)),
                i.square().mean((0, 2, 3)),
                (r * i).mean((0, 2, 3)),
            )
            with torch.no_grad():
                self.running_mean.lerp_(torch.stack((mr, mi)).detach(), self.momentum)
                self.running_cov.lerp_(
                    torch.stack((vr, vi, co)).detach(), self.momentum
                )
                self.num_batches_tracked.add_(1)
        else:
            mr, mi = self.running_mean.unbind(0)
            vr, vi, co = self.running_cov.unbind(0)
            r, i = (r - bc(mr), i - bc(mi))
        a, b, c = (vr.double() + self.eps, vi.double() + self.eps, co.double())
        det = (a * b - c * c).clamp_min(self.eps**2)
        s = det.sqrt()
        t = (a + b + 2 * s).sqrt()
        denom = s * t
        p, q, u = (
            ((b + s) / denom).to(r.dtype),
            ((a + s) / denom).to(r.dtype),
            (-c / denom).to(r.dtype),
        )
        wr, wi = (bc(p) * r + bc(u) * i, bc(u) * r + bc(q) * i)
        return torch.complex(
            bc(self.grr) * wr + bc(self.gri) * wi + bc(self.br),
            bc(self.gri) * wr + bc(self.gii) * wi + bc(self.bi),
        )


class ModReLU(nn.Module):
    def __init__(self, c, eps=1e-08):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, z):
        mag = z.abs()
        scale = F.relu(mag + self.bias[None, :, None, None]) / mag.clamp_min(self.eps)
        return z * scale


class ComplexBiMap(nn.Module):
    """Apply an unconstrained congruence followed by diagonal loading."""

    def __init__(self, d, eps0):
        super().__init__()
        self.wr = nn.Parameter(torch.eye(d))
        self.wi = nn.Parameter(torch.zeros(d, d))
        self.register_buffer("eye", torch.eye(d))
        self.eps0 = eps0

    def forward(self, g):
        w = torch.complex(self.wr, self.wi)
        return hermitian(w @ g @ w.mH) + self.eps0 * self.eye


def residual_path(cin, cout):
    return nn.Sequential(
        ComplexConv2d(cin, cout, (1, 5)),
        ComplexBatchNorm2d(cout),
        ModReLU(cout),
        ComplexConv2d(cout, cout, (3, 1)),
        ComplexBatchNorm2d(cout),
    )


class RiemannianModule(nn.Module):
    """Estimate a class-specific HPD matrix from the sample's frequency slices."""

    def __init__(self):
        super().__init__()
        self.layers_1 = residual_path(1, 16)
        self.layers_1_res = ComplexConv2d(1, 16, 1)
        self.activation = ModReLU(16)
        self.layers_2 = residual_path(16, 32)
        self.layers_2_res = ComplexConv2d(16, 32, 1)
        self.activation2 = ModReLU(32)
        self.layers_out = ComplexConv2d(32, 1, 3)
        self.bimap = ComplexBiMap(D, EPS0)

    def forward(self, x):
        z = self.activation(self.layers_1(x) + self.layers_1_res(x))
        z = self.activation2(self.layers_2(z) + self.layers_2_res(z))
        y = self.layers_out(z).squeeze(1)
        return self.bimap(hermitian(y @ y.mH / y.shape[-1]))


class BCSRGN(nn.Module):
    """Classify a batch of complex frequency slices in LOS, NLOS order."""

    def __init__(self):
        super().__init__()
        self.pair = nn.ModuleList([RiemannianModule(), RiemannianModule()])
        self.vec = HermitianVectorize(D)
        width = D**2
        self.classifier = nn.Linear(3 * width, 2)
        # Start with zero weights on the observed features. All weights are trainable.
        bound = 1 / math.sqrt(2 * width)
        nn.init.zeros_(self.classifier.weight[:, :width])
        nn.init.uniform_(self.classifier.weight[:, width:], -bound, bound)
        nn.init.uniform_(self.classifier.bias, -bound, bound)

    def forward(self, v, *, return_rm_logs=False):
        if v.shape[1:] != (D, S) or not v.is_complex():
            raise ValueError(
                f"Expected complex frequency slices of shape [B, {D}, {S}]"
            )
        observed = self.vec(observed_log(v))
        x = v.unsqueeze(1)
        estimates = torch.stack([rm(x) for rm in self.pair], dim=1)
        rm_logs = matrix_log(estimates)
        features = torch.cat((observed, self.vec(rm_logs).flatten(1)), dim=1)
        logits = self.classifier(features.to(self.classifier.weight.dtype))
        if return_rm_logs:
            return logits, rm_logs
        return logits
