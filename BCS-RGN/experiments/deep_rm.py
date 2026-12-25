from torch import nn
from bcs_rgn.model import RiemannianModule, ComplexConv2d, ComplexBatchNorm2d, ModReLU, hermitian
from bcs_rgn.experiment import seed_all

class DeepRM(RiemannianModule):
    """Add 16->32 residual block, preserve original spatial sizes and Gram/BiMap."""

    def __init__(self, cfg):
        super().__init__(cfg)
        c, h = (cfg.cr, 2 * cfg.cr)
        self.layers_2 = nn.Sequential(ComplexConv2d(c, h, (1, cfg.kw)), ComplexBatchNorm2d(h, cfg.bn_eps, cfg.bn_momentum), ModReLU(h, cfg.mod_eps), ComplexConv2d(h, h, (cfg.kf, 1)), ComplexBatchNorm2d(h, cfg.bn_eps, cfg.bn_momentum))
        self.layers_2_res = ComplexConv2d(c, h, 1)
        self.activation2 = ModReLU(h, cfg.mod_eps)
        self.layers_out = ComplexConv2d(h, 1, cfg.ko)

    def forward(self, v):
        z = self.activation(self.layers_1(v) + self.layers_1_res(v))
        z = self.activation2(self.layers_2(z) + self.layers_2_res(z))
        y = self.layers_out(z).squeeze(1)
        return self.bimap(hermitian(y @ y.mH / y.shape[-1]))

def build_pair(cfg, tc, device):
    branches = []
    for k in (0, 1):
        seed_all(tc.seed + k)
        branches.append(DeepRM(cfg))
    pair = nn.ModuleList(branches)
    if tc.precision == 'float64':
        pair = pair.double()
    return pair.to(device)
