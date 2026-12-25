from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F

@dataclass(frozen=True)
class ModelConfig:
    D: int = 15
    F: int = 79
    cr: int = 16
    ca: int = 16
    kw: int = 5
    kf: int = 3
    ko: int = 3
    ka: int = 3
    pool: int = 3
    da: int = 16
    la: int = 128
    lb: int = 128
    eps0: float = 1e-06
    bn_eps: float = 1e-05
    bn_momentum: float = 0.1
    mod_eps: float = 1e-08
    ln_eps: float = 1e-05

    @property
    def S(self):
        return self.F - self.D - 1


def hermitian(x):
    return (x + x.mH) * 0.5

def raw_hpd(v, eps0):
    """Fixed uncentered second moment, not centered covariance. v: [B,D,S]."""
    d, s = v.shape[-2:]
    return hermitian(v @ v.mH / s) + eps0 * torch.eye(d, device=v.device, dtype=v.dtype)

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
        kernel = torch.cat((torch.cat((self.wr, -self.wi), dim=1), torch.cat((self.wi, self.wr), dim=1)), dim=0)
        bias = torch.cat((self.br, self.bi))
        out = F.conv2d(torch.cat((z.real, z.imag), dim=1), kernel, bias, padding=self.padding)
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
        self.register_buffer('running_mean', torch.zeros(2, c))
        self.register_buffer('running_cov', torch.stack((torch.ones(c), torch.ones(c), torch.zeros(c))))
        self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))

    @staticmethod
    def bc(v):
        return v[None, :, None, None]

    def forward(self, z):
        r, i = (z.real, z.imag)
        bc = self.bc
        if self.training:
            mr, mi = (r.mean((0, 2, 3)), i.mean((0, 2, 3)))
            r, i = (r - bc(mr), i - bc(mi))
            vr, vi, co = (r.square().mean((0, 2, 3)), i.square().mean((0, 2, 3)), (r * i).mean((0, 2, 3)))
            with torch.no_grad():
                self.running_mean.lerp_(torch.stack((mr, mi)).detach(), self.momentum)
                self.running_cov.lerp_(torch.stack((vr, vi, co)).detach(), self.momentum)
                self.num_batches_tracked.add_(1)
        else:
            mr, mi = self.running_mean.unbind(0)
            vr, vi, co = self.running_cov.unbind(0)
            r, i = (r - bc(mr), i - bc(mi))
        a, b, c = (vr.double() + self.eps, vi.double() + self.eps, co.double())
        det = (a * b - c * c).clamp_min(self.eps ** 2)
        s = det.sqrt()
        t = (a + b + 2 * s).sqrt()
        denom = s * t
        p, q, u = (((b + s) / denom).to(r.dtype), ((a + s) / denom).to(r.dtype), (-c / denom).to(r.dtype))
        wr, wi = (bc(p) * r + bc(u) * i, bc(u) * r + bc(q) * i)
        return torch.complex(bc(self.grr) * wr + bc(self.gri) * wi + bc(self.br), bc(self.gri) * wr + bc(self.gii) * wi + bc(self.bi))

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
    """Unconstrained W, identity initialization; loading AFTER congruence."""

    def __init__(self, d, eps0):
        super().__init__()
        self.wr = nn.Parameter(torch.eye(d))
        self.wi = nn.Parameter(torch.zeros(d, d))
        self.register_buffer('eye', torch.eye(d))
        self.eps0 = eps0

    def forward(self, g):
        w = torch.complex(self.wr, self.wi)
        return hermitian(w @ g @ w.mH) + self.eps0 * self.eye

class RiemannianModule(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        c = cfg.cr
        self.layers_1 = nn.Sequential(ComplexConv2d(1, c, (1, cfg.kw)), ComplexBatchNorm2d(c, cfg.bn_eps, cfg.bn_momentum), ModReLU(c, cfg.mod_eps), ComplexConv2d(c, c, (cfg.kf, 1)), ComplexBatchNorm2d(c, cfg.bn_eps, cfg.bn_momentum))
        self.layers_1_res = ComplexConv2d(1, c, 1)
        self.activation = ModReLU(c, cfg.mod_eps)
        self.layers_out = ComplexConv2d(c, 1, cfg.ko)
        self.bimap = ComplexBiMap(cfg.D, cfg.eps0)

    def forward(self, v):
        z = self.activation(self.layers_1(v) + self.layers_1_res(v))
        y = self.layers_out(z).squeeze(1)
        g = hermitian(y @ y.mH / y.shape[-1])
        return self.bimap(g)

class HermitianVectorize(nn.Module):

    def __init__(self, d):
        super().__init__()
        self.register_buffer('upper', torch.triu_indices(d, d, offset=1), persistent=False)

    def forward(self, r):
        u = r[..., self.upper[0], self.upper[1]]
        return torch.cat((r.diagonal(dim1=-2, dim2=-1).real, math.sqrt(2) * u.real, math.sqrt(2) * u.imag), dim=-1)

