from __future__ import annotations
from experiments.io_utils import require
import numpy as np
import torch
from torch import nn
from experiments import classifier_init as classifier
from experiments import fusion as base
METHODS = {'SINGLE_RM': 16810}
SINGLE = 'SINGLE_RM'

class SharedRM(nn.Module):
    """One shared RM; both distances use its SAME sample-dependent HPD."""

    def __init__(self, full, cfg, device):
        super().__init__()
        self.D = cfg.D
        self.pair = nn.ModuleList([full.pair[0]])
        self.vec = full.vec
        self.matrix_log = full.matrix_log
        d = cfg.D ** 2
        with torch.random.fork_rng(devices=[]):
            self.classifier = nn.Linear(2 * d, 2, dtype=full.classifier.weight.dtype).to(device)
        with torch.no_grad():
            self.classifier.weight.copy_(full.classifier.weight[:, :2 * d])
            self.classifier.bias.copy_(full.classifier.bias)

    def forward(self, x, h, lc, details=False):
        hat = self.pair[0](x.unsqueeze(1))
        log = self.matrix_log(hat)
        ha = h.to(self.classifier.weight.dtype)
        hb = self.vec(log).to(self.classifier.weight.dtype)
        z = self.classifier(torch.cat((ha, hb), dim=1))
        err = torch.linalg.matrix_norm(log[:, None] - lc[None], ord='fro')
        if details:
            return (z, err, log, ha, hb, hat)
        return (z, err)

def build(method, cfg, tc, device):
    full = base.build(classifier, 'BCS_RGN', cfg, tc, device)
    initial_full = base.state_digest(full)
    initial_pair = base.state_digest(full.pair)
    initial_first = base.state_digest(full.pair[0])
    model = SharedRM(full, cfg, device)
    audit = {'initial_full_model_sha256': initial_full, 'initial_full_model_rm_sha256': initial_pair, 'initial_model_sha256': base.state_digest(model), 'initial_rm_sha256': base.state_digest(model.pair), 'initial_first_rm_sha256': initial_first, 'retained_first_rm_sha256': base.state_digest(model.pair[0])}
    return (model, audit)

@torch.no_grad()
def predict(model, v, ids, h, lc, means, tc, device):
    model.eval()
    store = {}
    wd = model.classifier.weight[1].double() - model.classifier.weight[0].double()
    bias = float((model.classifier.bias[1] - model.classifier.bias[0]).double())
    d2 = model.D ** 2
    for i in range(0, len(ids), tc.batch_size):
        jj = ids[i:i + tc.batch_size]
        z, e, logs, ha, hb, hat = model(base.batch(v, jj, tc, device), h[i:i + len(jj)].to(device), lc, True)
        score = z[:, 1].double() - z[:, 0].double()
        a = ha.double() @ wd[:d2]
        b = hb.double() @ wd[d2:]
        fr = torch.linalg.matrix_norm(hat[:, None].to(means.dtype) - means[None], ord='fro')
        q = dict(logit_los=z[:, 0], logit_nlos=z[:, 1], score=score, bias=torch.full_like(score, bias), score_A=a, score_B=b, e0_le=e[:, 0], e1_le=e[:, 1], e0_fro=fr[:, 0], e1_fro=fr[:, 1], geometry_score=e[:, 0] - e[:, 1])
        for k, x in q.items():
            store.setdefault(k, []).append(x.cpu().numpy())
    ans = {k: np.concatenate(x) for k, x in store.items()}
    ans['p_nlos'] = classifier.j.softmax_positive(np.column_stack((ans['logit_los'], ans['logit_nlos'])))
    require(all((len(x) == len(ids) and np.isfinite(x).all() for x in ans.values())), 'Invalid predictions')
    return ans

