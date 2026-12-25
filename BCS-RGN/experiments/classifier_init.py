import torch
from torch import nn
from experiments import selection as t
from experiments import centers as le

j, d = t.j, t.d


def build(cfg, tc, device):
    pair = d.build_pair(cfg, tc, device)
    vec = d.HermitianVectorize(cfg.D).to(device)
    dtype = torch.float64 if tc.precision == 'float64' else torch.float32
    width = cfg.D ** 2
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(tc.seed)
        reference = nn.Linear(2 * width, 2, dtype=dtype)
        torch.manual_seed(tc.seed)
        head = nn.Linear(3 * width, 2, dtype=dtype)
    with torch.no_grad():
        head.weight[:, :width].zero_()
        head.weight[:, width:].copy_(reference.weight)
        head.bias.copy_(reference.bias)
    return pair, vec, head.to(device)
